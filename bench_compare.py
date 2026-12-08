#!/usr/bin/env python3
"""Compare JVector commits, and the Panama and native vectorization providers, with BenchYAML.

Standalone: this one file clones JVector from GitHub into --work-dir and builds every ref from that clone, so no
local checkout is used. It needs git, JDK 22+, Python 3.8+, meson, ninja and a C++17 compiler.

Matrix: FP32 datasets and PQ datasets x metrics (dot, l2, cosine) x refs x providers x rounds, on-disk index.
Vectors must be unit length: then the three metrics rank neighbours identically and one ground truth serves all
of them. This is checked before the first run.

  ./bench_compare.py --dry-run
  ./bench_compare.py                                   # main: Panama vs native
  ./bench_compare.py --refs main,1683ae76,pr:870 --rounds 3
  ./bench_compare.py --refs main,someuser:my-branch    # a branch pushed to a fork
  ./bench_compare.py --pq-datasets "" --metrics dot    # quick FP32-only check
  ./bench_compare.py --plot-only

Refs: branch, tag, commit SHA, pr:<number>, or <github user>:<branch>. Branches are fetched on every run.
A commit SHA is searched for on every branch of --repo-url, then on every branch of r-devulap/jvector.
Finished runs are keyed by commit, settings, JDK and CPU, and are skipped on re-run (--fresh redoes them).
Outputs in --out: one plot per (FP32|PQ, metric), build_time_<metric>.png, results.csv, summary.txt, meta.json.
Protected datasets (dpr-gemma-1m) need --catalog /path/to/protected-catalog.yaml and S3 credentials.
"""
import argparse
import csv
import fcntl
import glob
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import time

REPO_URL = "https://github.com/datastax/jvector.git"
FORK_URL = "https://github.com/r-devulap/jvector.git"
FORK_NAME = "r-devulap"
FP32_DATASETS = "sift-128-euclidean,e5-base-v2-100k,openai-v3-large-3072-100k"
PQ_DATASETS = "dpr-gemma-1m,cohere-english-v3-1M,ada002-1M"
METRICS = {"dot": "DOT_PRODUCT", "l2": "EUCLIDEAN", "cosine": "COSINE"}
METRIC_NAMES = {"dot": "dot product", "l2": "L2 (Euclidean)", "cosine": "cosine"}
PROVIDERS = ("panama", "native")
CATALOG_DIR = "jvector-examples/yaml-configs/dataset-catalogs"
METADATA = "jvector-examples/yaml-configs/dataset-metadata.yml"
EXAMPLE_SRC = "jvector-examples/src/main/java/io/github/jbellis/jvector/example"


def csv_list(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawTextHelpFormatter)
    g = p.add_argument_group("what to compare")
    g.add_argument("--refs", default="main", help="comma list; the first is the baseline (default: %(default)s)")
    g.add_argument("--repo-url", default=REPO_URL, help="default: %(default)s")
    g.add_argument("--providers", default="panama,native", help="default: %(default)s")
    g.add_argument("--fp32-datasets", default=FP32_DATASETS, help='"" skips FP32 (default: %(default)s)')
    g.add_argument("--pq-datasets", default=PQ_DATASETS, help='"" skips PQ (default: %(default)s)')
    g.add_argument("--metrics", default="dot,l2,cosine", help="default: %(default)s")
    g.add_argument("--mfactors", default="8", help="PQ dimensions per subspace (default: %(default)s)")
    g.add_argument("--rounds", type=int, default=1, help="repeats; the median is reported (default 1)")
    g = p.add_argument_group("index and search")
    g.add_argument("--degree", type=int, default=32)
    g.add_argument("--ef", type=int, default=100, help="efConstruction")
    g.add_argument("--overflow", default="1.2f")
    g.add_argument("--pq-k", type=int, default=256)
    g.add_argument("--topk", type=int, default=10)
    g.add_argument("--overquery", default="1,2,3,5,8,12")
    g = p.add_argument_group("environment")
    g.add_argument("--work-dir", default="bench-compare", help="clone, builds, datasets (default: ./%(default)s)")
    g.add_argument("--out", help="results directory (default: <work-dir>/results/<host>)")
    g.add_argument("--dataset-cache", help="default: $DATASET_CACHE_DIR, else <work-dir>/dataset_cache")
    g.add_argument("--catalog", action="append", default=[], help="extra dataset catalog YAML (repeatable)")
    g.add_argument("--java", default="java")
    g.add_argument("--xmx", help="JVM heap (default: 60%% of RAM, at most 64g)")
    g.add_argument("--jvm-args", default="", help="extra JVM arguments for every run")
    g = p.add_argument_group("control")
    g.add_argument("--dry-run", action="store_true", help="resolve refs and print the plan")
    g.add_argument("--plot-only", action="store_true", help="re-plot --out; no git, JDK or build needed")
    g.add_argument("--fresh", action="store_true", help="redo finished runs")
    return p.parse_args()


# ------------------------------------------------------------------------------------------------ git and build
def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit(f"{shlex.join(cmd)} failed:\n{r.stderr.strip()}")
    return r.stdout.strip()


def logged(cmd, cwd, log):
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        with open(log) as f:
            sys.exit(f"{shlex.join(cmd)} failed; end of {log}:\n" + "".join(f.readlines()[-40:]))


def clone(url, path):
    if not os.path.isdir(path):
        print(f"cloning {url}", flush=True)
        run(["git", "clone", "-q", "--no-checkout", url, path])
    elif run(["git", "-C", path, "remote", "get-url", "origin"]) != url:
        sys.exit(f"{path} is a clone of another URL; use a different --work-dir")
    run(["git", "-C", path, "fetch", "-q", "--prune", "--tags", "--force", "origin"])


def resolve(repo, url, ref):
    """Commit SHA of a ref as it is on GitHub now."""
    def parse(name):
        r = subprocess.run(["git", "-C", repo, "rev-parse", "-q", "--verify", name + "^{commit}"],
                           capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    fetch = None
    if ref.startswith("pr:"):
        fetch = ("origin", f"pull/{ref[3:]}/head")
    elif ":" in ref:
        user, branch = ref.split(":", 1)
        fetch = (re.sub(r"github\.com([:/])[^/]+/", rf"github.com\g<1>{user}/", url), branch)
    if fetch:
        run(["git", "-C", repo, "fetch", "-q", *fetch])
        return parse("FETCH_HEAD")
    # remote branches first: the clone's own local branches are never updated
    sha = parse("refs/remotes/origin/" + ref) or parse("refs/tags/" + ref)
    if sha:
        return sha
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", ref):
        sys.exit(f"ref {ref} not found in {url}")
    sha = parse(ref)
    if not sha:
        print(f"{ref} not found in {url}; searching {FORK_URL}", flush=True)
        # no tags: the fork's must not overwrite upstream's
        run(["git", "-C", repo, "fetch", "-q", "--no-tags", FORK_URL, f"+refs/heads/*:refs/remotes/{FORK_NAME}/*"])
        sha = parse(ref)
    if not sha:
        sys.exit(f"commit {ref} not found in {url} or {FORK_URL}")
    branches = run(["git", "-C", repo, "for-each-ref", "--contains", sha, "--format=%(refname:short)",
                    "refs/remotes"]).split()
    branches = [b for b in branches if b not in ("origin", "origin/HEAD")]
    shown = ", ".join(branches[:5]) + (f" and {len(branches) - 5} more" if len(branches) > 5 else "")
    print(f"found {ref} " + (f"in {shown}" if branches else "on no fetched branch"), flush=True)
    return sha


def config_format(repo, sha):
    """'current', or 'legacy' for commits before #796 (yamlSchemaVersion 1)."""
    def show(name):
        return subprocess.run(["git", "-C", repo, "show", f"{sha}:{EXAMPLE_SRC}/yaml/{name}"],
                              capture_output=True, text=True).stdout
    if "jvector.bench.runConfig" in show("RunConfig.java"):
        return "current"
    if "public List<String> reranking" in show("ConstructionParameters.java"):
        return "legacy"
    sys.exit(f"{sha[:8]}: this script cannot write that commit's BenchYAML config format")


def build(a, repo, sha):
    wt = os.path.join(a.work_dir, "worktrees", sha[:8])
    cpfile = wt + ".classpath"
    if not os.path.isdir(wt):
        run(["git", "-C", repo, "worktree", "prune"])
        run(["git", "-C", repo, "worktree", "add", "--detach", wt, sha])
    for src in a.catalog:
        shutil.copy2(src, os.path.join(wt, CATALOG_DIR, os.path.basename(src)))
    if not os.path.isfile(cpfile):
        run(["git", "-C", wt, "submodule", "update", "--init", "--recursive"])
        # an interrupted meson download leaves a directory that meson will not retry
        for wrap in glob.glob(os.path.join(wt, "jvector-native", "src", "main", "*", "subprojects", "*.wrap")):
            m = re.search(r"^directory\s*=\s*(\S+)", open(wrap).read(), re.M)
            d = m and os.path.join(os.path.dirname(wrap), m.group(1))
            if d and os.path.isdir(d) and not os.path.isfile(os.path.join(d, "meson.build")):
                shutil.rmtree(d)
        print(f"building {sha[:8]} (several minutes the first time)", flush=True)
        logged([os.path.join(wt, "mvnw"), "-B", "-q", "-pl", "jvector-examples", "-am", "package",
                "dependency:build-classpath", f"-Dmdep.outputFile={cpfile}.tmp", "-DskipTests",
                "-Dmaven.javadoc.skip=true", "-Drat.skip=true"], wt, wt + ".build.log")
        os.rename(cpfile + ".tmp", cpfile)
    cp = os.path.join(wt, "jvector-examples", "target", "classes") + os.pathsep + open(cpfile).read().strip()
    if "jvector-native" not in cp:
        sys.exit(f"{sha[:8]}: the classpath lacks jvector-native (see {wt}.build.log)")
    return wt, cp


def write_metadata(wt, datasets, metric):
    """The metric comes from this script, never from the commit's own dataset-metadata.yml."""
    with open(os.path.join(wt, METADATA), "w") as f:
        for ds in datasets:
            f.write(f"{ds}:\n  similarity_function: {METRICS[metric]}\n  load_behavior: NO_SCRUB\n")


UNIT_CHECK_JAVA = """
import io.github.jbellis.jvector.example.benchmarks.datasets.DataSets;

public class CheckUnit {
    public static void main(String[] args) {
        for (String name : args) {
            var ds = DataSets.loadDataSet(name).orElseThrow(() -> new IllegalArgumentException(
                    name + " is in no dataset catalog (protected datasets need --catalog)")).getDataSet();
            var base = ds.getBaseRavv();
            double worst = 0;
            for (int i = 0; i < base.size(); i += Math.max(1, base.size() / 1000)) {
                var v = base.getVector(i);
                double s = 0;
                for (int j = 0; j < v.length(); j++) s += (double) v.get(j) * v.get(j);
                worst = Math.max(worst, Math.abs(Math.sqrt(s) - 1));
            }
            System.out.printf("CHECK %s %d %f%n", name, base.dimension(), worst);
        }
    }
}
"""


def check_unit_length(a, wt, cp, datasets):
    """Downloads missing datasets. Returns {dataset: dimension}."""
    write_metadata(wt, datasets, "dot")
    src = os.path.join(a.out, "CheckUnit.java")
    open(src, "w").write(UNIT_CHECK_JAVA)
    log = os.path.join(a.out, "check-datasets.log")
    print(f"checking datasets (missing ones are downloaded), log: {log}", flush=True)
    os.environ["DATASET_CACHE_DIR"] = a.dataset_cache
    logged([a.java, f"-Xmx{a.xmx}", "--add-modules=jdk.incubator.vector", "-cp", cp, src, *datasets], wt, log)
    dims = {}
    for name, dim, worst in re.findall(r"^CHECK (\S+) (\d+) ([\d.]+)", open(log).read(), re.M):
        if float(worst) > 1e-3:
            sys.exit(f"{name} is not unit length (norm off by {worst}); its ground truth is valid for one metric only")
        dims[name] = int(dim)
    return dims


# ------------------------------------------------------------------------------------------------ configs
def index_yaml(a, ds, mf, fmt):
    """mf is None for FP32."""
    comp = "    - type: None\n" if mf is None else (
        f"    - type: PQ\n      parameters:\n        mFactor: {mf}\n        k: {a.pq_k}\n"
        "        anisotropicThreshold: -1.0\n")
    legacy = fmt == "legacy"
    return (f"yamlSchemaVersion: {1 if legacy else 3}\nonDiskIndexVersion: {6 if legacy else 7}\n\ndataset: {ds}\n\n"
            "construction:\n" + ("" if legacy else "  type: onDisk\n") +
            f"  outDegree: [{a.degree}]\n  efConstruction: [{a.ef}]\n  neighborOverflow: [{a.overflow}]\n"
            "  addHierarchy: [Yes]\n  refineFinalGraph: [Yes]\n  fusedGraph: [No]\n  compression:\n" + comp +
            ("  reranking: [FP]\n" if legacy else "  reranking:\n    type: FP32\n") +
            "  useSavedIndexIfExists: No\n\n"
            f"search:\n  topKOverquery:\n    {a.topk}: [{', '.join(str(float(x)) for x in csv_list(a.overquery))}]\n"
            "  useSearchPruning: [No]\n  compression:\n" + comp)


def run_config_yaml(logdir, fmt):
    legacy = fmt == "legacy"
    times = "index_build_time_s, index_quant_time_s"
    return (f"yamlSchemaVersion: 1\nonDiskIndexVersion: {6 if legacy else 7}\n\n"
            "benchmarks:\n  throughput: [ AVG ]\n  latency:    [ AVG ]\n  count:      [ visited ]\n"
            "  accuracy:   [ recall ]\n\n" +
            ("" if legacy else "measurement:\n  throughput:\n    passes: 3\n\n") +
            "console:\n  benchmarks:\n    throughput: [ AVG ]\n    accuracy:   [ recall ]\n"
            "  metrics:\n    construction: [ index_build_time_s ]\n\n"
            f"logging:\n  dir: {logdir}\n  runId: run\n  type: csv\n"
            "  benchmarks:\n    throughput: [ AVG ]\n    latency:    [ AVG ]\n    count:      [ visited ]\n"
            f"    accuracy:   [ recall ]\n  metrics:\n    construction: [ {times} ]\n")


# ------------------------------------------------------------------------------------------------ runs
def cases(meta):
    """Every (group, dataset, mfactor, metric) of the matrix."""
    for metric in meta["metrics"]:
        for ds in meta["fp32"]:
            yield "fp32", ds, None, metric
        for mf in meta["mfactors"]:
            for ds in meta["pq"]:
                yield f"pq-mf{mf}", ds, mf, metric


def run_dir(out, sha, group, ds, metric, prov, rnd):
    return os.path.join(out, "runs", f"{sha[:8]}__{group}__{ds}__{metric}__{prov}__r{rnd}")


def find_csv(rd):
    found = sorted(glob.glob(os.path.join(rd, "logging", "*", "experiments.csv")))
    return found[-1] if found else None


def run_one(a, ref, built, datasets, case, prov, rnd, tag):
    group, ds, mf, metric = case
    sha, fmt, wt, cp = ref["sha"], ref["format"], built[0], built[1]
    rd = run_dir(a.out, sha, group, ds, metric, prov, rnd)
    flags = ["--enable-native-access=ALL-UNNAMED", "--add-modules=jdk.incubator.vector", f"-Xmx{a.xmx}",
             *shlex.split(a.jvm_args)]
    index = index_yaml(a, ds, mf, fmt)
    stamp = hashlib.sha256((sha + metric + index + " ".join(flags) + a.platform).encode()).hexdigest()
    done = os.path.join(rd, "DONE")
    if not a.fresh and os.path.isfile(done) and open(done).read().strip() == stamp:
        print(f"{tag}  already done")
        return True
    shutil.rmtree(rd, ignore_errors=True)
    os.makedirs(rd)
    cfg, rcfg = os.path.join(rd, "index.yml"), os.path.join(rd, "run-config.yml")
    open(cfg, "w").write(index)
    open(rcfg, "w").write(run_config_yaml(os.path.join(rd, "logging"), fmt))
    write_metadata(wt, datasets, metric)
    props, cfg_arg = [f"-Djvector.vectorization_provider={prov}"], cfg
    if fmt == "legacy":  # old BenchYAML reads both files only from fixed places under yaml-configs/
        shutil.copy2(rcfg, os.path.join(wt, "jvector-examples", "yaml-configs", "run-config.yml"))
        cfg_arg = f"bench-compare-{ds}.yml"
        shutil.copy2(cfg, os.path.join(wt, "jvector-examples", "yaml-configs", "index-parameters", cfg_arg))
    else:
        props.append(f"-Djvector.bench.runConfig={rcfg}")
    for d in ("compressor_cache", "pq_cache", "index_cache"):  # every run trains and builds afresh
        shutil.rmtree(os.path.join(wt, d), ignore_errors=True)
    cmd = [a.java, *flags, *props, "-cp", cp, "io.github.jbellis.jvector.example.BenchYAML", cfg_arg]
    print(f"{time.strftime('%H:%M:%S')} {tag}  running", flush=True)
    t = time.time()
    log = os.path.join(rd, "bench.log")
    with open(log, "w") as f:
        f.write("$ " + shlex.join(cmd) + "\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=wt, env=dict(os.environ, DATASET_CACHE_DIR=a.dataset_cache),
                            stdout=f, stderr=subprocess.STDOUT).returncode
    used = re.search(r"Dataset similarity function is (\w+)", open(log, errors="replace").read())
    wrong = used and used.group(1) != METRICS[metric]
    if rc != 0 or not find_csv(rd) or wrong:
        why = f"ran with {used.group(1)}" if wrong else f"exit {rc}"
        print(f"{tag}  FAILED ({why}), see {log}", flush=True)
        return False
    open(done, "w").write(stamp + "\n")
    print(f"{tag}  done in {(time.time() - t) / 60:.1f} min", flush=True)
    return True


# ------------------------------------------------------------------------------------------------ machine, results
def platform_id(java, machine):
    """The JDK build and CPU a result belongs to; a saved result from any other is not reused."""
    jdk = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    jdk = "\n".join(x for x in jdk.splitlines() if not x.startswith("Picked up "))  # echo of JAVA_TOOL_OPTIONS
    return "\n".join([jdk, machine["arch"], machine["cpu"], str(machine["cpus"]), ",".join(machine["simd"])])


def mem_gb():
    try:
        return int(re.search(r"MemTotal:\s*(\d+)", open("/proc/meminfo").read()).group(1)) / 1024 / 1024
    except (OSError, AttributeError):
        return 0


def machine_info(java):
    cpu, flags = platform.processor() or "unknown CPU", []
    try:
        text = open("/proc/cpuinfo").read()
        m = re.search(r"^[Mm]odel [Nn]ame\s*:\s*(.+)$", text, re.M)
        if m:
            cpu = m.group(1).strip()
        else:
            m = re.search(r"Model name:\s*(.+)", subprocess.run(["lscpu"], capture_output=True, text=True).stdout)
            cpu = m.group(1).strip() if m else cpu
        m = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", text, re.M)
        flags = m.group(1).split() if m else []
    except OSError:
        pass
    try:
        version = subprocess.run([java, "-version"], capture_output=True, text=True).stderr.strip().splitlines()[0]
    except (OSError, IndexError):
        sys.exit(f"cannot run {java}")
    return {"host": socket.gethostname(), "cpu": cpu, "cpus": os.cpu_count(), "mem_gb": round(mem_gb(), 1),
            "arch": platform.machine(), "kernel": platform.release(), "java": version,
            "simd": [x for x in ("avx2", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16", "avx512_fp16", "asimd",
                                 "asimddp", "sve", "sve2") if x in flags]}


def thread_counts(out):
    for p in sorted(glob.glob(os.path.join(out, "runs", "*", "logging", "*", "sys_info.json"))):
        try:
            t = json.load(open(p))["threads"]
            qps = t.get("query_throughput_parallelism")
            # throughput runs a parallel stream on the common pool, and the calling thread works too
            if qps and qps == t.get("fjp_common_parallelism"):
                qps += 1
            return {"build": t["build_executor_parallelism"], "latency": t["query_latency_threads"], "qps": qps}
        except (OSError, ValueError, KeyError):
            continue
    return None


def num(row, col):
    try:
        return float(row[col])
    except (KeyError, ValueError, TypeError):
        return None


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def load(out, meta):
    """(ref label, group, dataset, metric, provider) -> medians over rounds."""
    agg = {}
    for ref in meta["refs"]:
        for group, ds, _, metric in cases(meta):
            for prov in meta["providers"]:
                rounds = []
                for rnd in range(1, meta["rounds"] + 1):
                    rd = run_dir(out, ref["sha"], group, ds, metric, prov, rnd)
                    if os.path.isfile(os.path.join(rd, "DONE")) and find_csv(rd):
                        with open(find_csv(rd), newline="") as f:
                            rounds.append(list(csv.DictReader(f)))
                if not rounds:
                    continue
                rows = [r for rs in rounds for r in rs]
                build_s = med([num(r, "construction.index_build_time_s") for r in rows])
                pq = [num(r, f"construction.index_quant_time_s.PQ.{k}") for r in rows
                      for k in ("compute_time_s", "encoding_time_s")]
                curve = {}
                for oq in sorted({num(r, "overquery") for r in rows} - {None}):
                    sel = [r for r in rows if num(r, "overquery") == oq]
                    curve[oq] = {k: med([num(r, c) for r in sel]) for k, c in (
                        ("recall", f"search.accuracy.recall_at_{meta['topk']}"), ("qps", "search.throughput.avg_qps"),
                        ("latency", "search.latency.mean_ms"))}
                pairs = [a + b for a, b in zip(pq[::2], pq[1::2]) if a is not None and b is not None]
                agg[(ref["label"], group, ds, metric, prov)] = {
                    "rounds": len(rounds), "build": build_s, "pq": med(pairs), "curve": curve}
    return agg


def write_tables(out, meta, agg):
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ref", "sha", "group", "dataset", "metric", "provider", "rounds", "overquery", "recall", "qps",
                    "latency_ms", "build_s", "pq_train_encode_s"])
        shas = {r["label"]: r["sha"] for r in meta["refs"]}
        for (label, group, ds, metric, prov), e in sorted(agg.items()):
            for oq, c in e["curve"].items():
                w.writerow([label, shas[label], group, ds, metric, prov, e["rounds"], oq, c["recall"], c["qps"],
                            c["latency"], e["build"], e["pq"]])

    def speedup(x, y):
        """Median over overquery points of y's QPS divided by x's."""
        if not x or not y:
            return None
        return med([y["curve"][o]["qps"] / x["curve"][o]["qps"] for o in x["curve"]
                    if o in y["curve"] and x["curve"][o]["qps"] and y["curve"][o]["qps"]])

    base = meta["refs"][0]["label"]
    lines = ["QPS ratios (median over overquery points); above 1 is faster. Build ratios: above 1 builds faster.", ""]
    for group, ds, _, metric in cases(meta):
        for ref in meta["refs"]:
            label = ref["label"]
            comparisons = []
            if set(meta["providers"]) == set(PROVIDERS):
                comparisons.append(("native vs panama", agg.get((label, group, ds, metric, "panama")),
                                    agg.get((label, group, ds, metric, "native"))))
            if label != base:
                comparisons += [(f"{prov} vs {base}", agg.get((base, group, ds, metric, prov)),
                                 agg.get((label, group, ds, metric, prov))) for prov in meta["providers"]]
            for name, x, y in comparisons:
                r = speedup(x, y)
                if r is None:
                    continue
                b = f"{x['build'] / y['build']:.2f}" if x["build"] and y["build"] else "-"
                lines.append(f"{group:9s} {metric:6s} {ds:28s} {label:14s} {name:24s} QPS {r:5.2f}  build {b}")
    text = "\n".join(lines) + "\n"
    open(os.path.join(out, "summary.txt"), "w").write(text)
    print("\n" + text)


# ------------------------------------------------------------------------------------------------ plots
def ensure_matplotlib(work_dir):
    try:
        import matplotlib  # noqa: F401
        return
    except ImportError:
        pass
    venv = os.path.join(work_dir, ".venv")
    py = os.path.join(venv, "bin", "python")
    if os.environ.get("BENCH_COMPARE_REEXEC"):
        sys.exit("matplotlib is still not importable")
    if not os.path.isfile(py):
        subprocess.run([sys.executable, "-m", "venv", venv], check=True)
    subprocess.run([py, "-m", "pip", "install", "-q", "matplotlib"], check=True)
    os.environ["BENCH_COMPARE_REEXEC"] = "1"
    os.execv(py, [py] + sys.argv)


COLORS = {"panama": "#f47230", "native": "#257de0"}
MARKERS = {"panama": "o", "native": "s"}
PROVIDER_NAMES = {"panama": "Panama (Java Vector API)", "native": "native (Highway)"}
STYLES = ["-", "--", ":", "-."]


def header_lines(meta, group, metric):
    """Condensed setup: machine, benchmark settings, commits. group is None for the build-time plot."""
    m, t = meta["machine"], meta.get("threads")
    cpu = re.sub(r"\s+", " ", re.sub(r"\(R\)|\(TM\)|CPU|@.*$", "", m["cpu"])).strip()
    jdk = re.search(r'version "([^"]+)"', m["java"])
    simd = "AVX-512" if "avx512f" in m["simd"] else "AVX2" if "avx2" in m["simd"] else "SVE" if "sve" in m["simd"] \
        else "NEON" if "asimd" in m["simd"] else "?"
    machine = (f"{cpu} ({simd}) · {m['cpus']} vCPU · {m['mem_gb']:.0f} GB · JDK {jdk.group(1) if jdk else '?'} · "
               f"heap {meta['xmx']}" + (f" · {meta['jvm_args']}" if meta["jvm_args"] else ""))
    settings = f"M={meta['degree']} · efC={meta['ef']} · overflow {meta['overflow'].rstrip('f')}"
    if group and group != "fp32":
        settings += f" · PQ mFactor {group.split('mf')[1]}, k={meta['pq_k']}, FP32 rerank"
    if group:
        settings += f" · top-{meta['topk']} · overquery {meta['overquery']}"
    if t:
        settings += f" · threads: build {t['build']}" + (f", latency {t['latency']}, QPS {t['qps']}" if group else "")
    settings += f" · median of {meta['rounds']}"
    # line styles identify the commits in the curve plots; bars have none
    commits = "     ".join((f"{STYLES[i % 4]} " if group and len(meta["refs"]) > 1 else "") +
                          f"{r['label']} = {r['sha'][:8]}" for i, r in enumerate(meta["refs"]))
    return [machine, settings, commits]


def new_figure(plt, meta, title, lines, nrow, ncol):
    head, body = 0.5 + 0.18 * len(lines), 3.5 * nrow
    width = max(12.0, 4.6 * ncol)
    fig = plt.figure(figsize=(width, head + body), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[head, body])
    top.text(0.01, 1 - 0.08 / head, title, va="top", fontsize=14, fontweight="bold")
    top.text(0.01, 1 - 0.4 / head, "\n".join(lines), va="top", fontsize=9, color="#444444", linespacing=1.4)
    return fig, bottom, bottom.subplots(nrow, ncol, squeeze=False)


def plot(out, meta, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True, "savefig.dpi": 160, "legend.frameon": False})
    refs, provs = meta["refs"], meta["providers"]
    entries = [(i, r["label"], p) for i, r in enumerate(refs) for p in provs]
    groups = (["fp32"] if meta["fp32"] else []) + [f"pq-mf{m}" for m in meta["mfactors"] if meta["pq"]]
    written = []

    def save(fig, bottom, handles, name, loc="outside lower center", **style):
        bottom.legend(handles=handles, loc=loc, ncol=min(len(provs) if len(refs) > 1 else 4, len(handles)), **style)
        fig.savefig(os.path.join(out, name))
        plt.close(fig)
        written.append(name)

    for metric in meta["metrics"]:
        for group in groups:
            datasets = meta["fp32"] if group == "fp32" else meta["pq"]
            if not any(k[1] == group and k[3] == metric for k in agg):
                continue
            fig, bottom, axs = new_figure(plt, meta, f"JVector: {'FP32' if group == 'fp32' else 'PQ'}, "
                                          f"{METRIC_NAMES[metric]}", header_lines(meta, group, metric), 2,
                                          len(datasets))
            for col, ds in enumerate(datasets):
                for row, (field, ylabel) in enumerate((("qps", "throughput (queries/s)"),
                                                       ("latency", "mean latency (ms)"))):
                    ax = axs[row][col]
                    for i, label, prov in entries:
                        e = agg.get((label, group, ds, metric, prov))
                        pts = sorted((c["recall"], c[field]) for c in e["curve"].values()
                                     if c["recall"] is not None and c[field]) if e else []
                        if pts:
                            ax.plot(*zip(*pts), STYLES[i % 4], color=COLORS[prov], marker=MARKERS[prov], lw=1.0, ms=4)
                    dim = meta.get("dims", {}).get(ds)
                    ax.set_title(f"{ds}" + (f" ({dim}d)" if dim else ""))
                    ax.set_xlabel(f"recall@{meta['topk']}")
                    if col == 0:
                        ax.set_ylabel(ylabel)
            handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], ls=STYLES[i % 4], lw=1.0, ms=4,
                              label=f"{label} · {PROVIDER_NAMES[p]}") for i, label, p in entries]
            save(fig, bottom, handles, f"{group}_{metric}.png")

        columns = [(g, ds) for g in groups for ds in (meta["fp32"] if g == "fp32" else meta["pq"])]
        if not any(k[3] == metric for k in agg):
            continue
        fig, bottom, axs = new_figure(plt, meta, f"JVector: index build time, {METRIC_NAMES[metric]} (lower is better)",
                                      header_lines(meta, None, metric),
                                      len(groups), max(len(meta["fp32"]), len(meta["pq"])))
        for ax in axs.flat:
            ax.set_visible(False)
        for group, ds in columns:
            datasets = meta["fp32"] if group == "fp32" else meta["pq"]
            ax = axs[groups.index(group)][datasets.index(ds)]
            ax.set_visible(True)
            for x, (i, label, prov) in enumerate(entries):
                e = agg.get((label, group, ds, metric, prov))
                if e and e["build"]:
                    ax.bar(x, e["build"], color=COLORS[prov], alpha=1 - 0.2 * (i % 4), hatch="/" * (i % 4) or None,
                           edgecolor="white")
                    ax.text(x, e["build"], f"{e['build']:.0f}", ha="center", va="bottom", fontsize=8)
            ax.set_title(f"{group} · {ds}")
            ax.set_xticks([])
            ax.set_ylabel("seconds")
            ax.margins(y=0.12)
        handles = [Patch(facecolor=COLORS[p], alpha=1 - 0.2 * (i % 4), hatch="/" * (i % 4) or None, edgecolor="white",
                         label=f"{label} · {PROVIDER_NAMES[p]}") for i, label, p in entries]
        # above the panels, where it is read before the bars
        save(fig, bottom, handles, f"build_time_{metric}.png", "outside upper left", fontsize=11,
             handlelength=2.4, handleheight=1.4)
    print(f"plots written to {out}: {', '.join(written) or 'none'}")


def report(out, meta, work_dir):
    meta["threads"] = thread_counts(out) or meta.get("threads")
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    agg = load(out, meta)
    if not agg:
        sys.exit(f"no finished runs in {out}")
    write_tables(out, meta, agg)
    ensure_matplotlib(work_dir)
    plot(out, meta, agg)


# ------------------------------------------------------------------------------------------------ main
def main():
    a = parse_args()
    a.work_dir = os.path.abspath(a.work_dir)
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname())
    a.out = os.path.abspath(a.out or os.path.join(a.work_dir, "results", host))
    if a.plot_only:
        path = os.path.join(a.out, "meta.json")
        if not os.path.isfile(path):
            sys.exit(f"no {path}")
        report(a.out, json.load(open(path)), a.work_dir)
        return

    if not a.dry_run:  # first: installing it restarts the script, which must not happen between runs
        ensure_matplotlib(a.work_dir)
    a.dataset_cache = os.path.abspath(a.dataset_cache or os.environ.get("DATASET_CACHE_DIR")
                                      or os.path.join(a.work_dir, "dataset_cache"))
    a.catalog = [os.path.abspath(c) for c in a.catalog]
    a.xmx = a.xmx or f"{max(8, min(64, int((mem_gb() or 32) * 0.6)))}g"
    fp32, pq, metrics = csv_list(a.fp32_datasets), csv_list(a.pq_datasets), csv_list(a.metrics)
    providers, labels = csv_list(a.providers), csv_list(a.refs)
    mfactors = [int(x) for x in csv_list(a.mfactors)] if pq else []
    bad = [x for x in metrics if x not in METRICS] + [x for x in providers if x not in PROVIDERS]
    if bad or not (fp32 or pq) or not (metrics and providers and labels):
        sys.exit(f"bad or empty selection {bad}")

    os.makedirs(a.work_dir, exist_ok=True)
    lock = open(os.path.join(a.work_dir, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another run is using {a.work_dir}")
    repo = os.path.join(a.work_dir, "repo")
    clone(a.repo_url, repo)
    refs = []
    for label in labels:
        sha = resolve(repo, a.repo_url, label)
        refs.append({"label": label, "sha": sha, "format": config_format(repo, sha),
                     "subject": run(["git", "-C", repo, "log", "-1", "--format=%s", sha])})

    meta = {"refs": refs, "providers": providers, "fp32": fp32, "pq": pq, "metrics": metrics, "mfactors": mfactors,
            "rounds": a.rounds, "degree": a.degree, "ef": a.ef, "overflow": a.overflow, "pq_k": a.pq_k,
            "topk": a.topk, "overquery": a.overquery, "xmx": a.xmx, "jvm_args": a.jvm_args,
            "machine": machine_info(a.java)}
    a.platform = platform_id(a.java, meta["machine"])
    matrix = list(cases(meta))
    total = len(matrix) * len(refs) * len(providers) * a.rounds
    for r in refs:
        print(f"ref      : {r['label']} = {r['sha'][:8]} {r['subject']} ({r['format']} config format)")
    print(f"FP32     : {', '.join(fp32) or '-'}\nPQ       : {', '.join(pq) or '-'} (mFactor {mfactors})")
    print(f"metrics  : {', '.join(metrics)} · providers {', '.join(providers)} · rounds {a.rounds}")
    print(f"runs     : {total} · heap {a.xmx}\noutput   : {a.out}\ndatasets : {a.dataset_cache}")
    if a.dry_run:
        return

    version = re.search(r'version "(\d+)', meta["machine"]["java"])
    missing = [t for t in ("meson", "ninja") if not shutil.which(t)]
    if not version or int(version.group(1)) < 22 or missing:
        sys.exit(f"need JDK 22+ and meson, ninja (java: {meta['machine']['java']}; missing: {missing})")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.dataset_cache, exist_ok=True)
    built = {r["sha"]: build(a, repo, r["sha"]) for r in refs}
    datasets = list(dict.fromkeys(fp32 + pq))
    checker = next((r for r in refs if r["format"] == "current"), None)
    if checker:
        meta["dims"] = check_unit_length(a, *built[checker["sha"]], datasets)
    else:
        print("WARNING: no ref with the current config format; unit length of the datasets is NOT checked")
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2)

    n, streak, failed = 0, 0, []
    for rnd in range(1, a.rounds + 1):
        for k, case in enumerate(matrix):
            # refs and providers of one case run back to back, in alternating order, to cancel drift
            order = [(r, p) for r in refs for p in providers]
            if (k + rnd) % 2 == 0:
                order.reverse()
            for ref, prov in order:
                n += 1
                tag = f"[{n}/{total}] r{rnd} {case[0]} {case[1]} {case[3]} {ref['label']} {prov}"
                if run_one(a, ref, built[ref["sha"]], datasets, case, prov, rnd, tag):
                    streak = 0
                else:
                    failed.append(tag)
                    streak += 1
                    if streak >= 3:
                        sys.exit("3 runs in a row failed; stopping. Finished runs are kept.")
        if rnd < a.rounds:
            try:  # interim results after every round
                report(a.out, meta, a.work_dir)
            except SystemExit as e:
                print(e)
    report(a.out, meta, a.work_dir)
    if failed:
        sys.exit(f"{len(failed)} run(s) failed:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
