/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.disk.MemorySegmentReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * On a memory-mapped on-disk graph, the native provider scores full-resolution vectors where they are, and gets
 * exactly the scores of reading each vector and scoring it pair by pair: inline vectors with unaligned and
 * page-aligned records (several records per page, and records larger than a page), and separated vectors. The Panama
 * support (Panama22VectorUtilSupport) reads them in place too, and must match its own pair-by-pair scores.
 */
class NativeInPlaceScoringTest {
    private static final int N = 300;
    private static final int[] DIMENSIONS = {3, 37, 130, 768, 1100};
    private static final VectorSimilarityFunction[] FUNCTIONS = VectorSimilarityFunction.values();

    @TempDir
    Path directory;

    @Test
    void inlineUnaligned() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.INLINE, null);
    }

    @Test
    void inlinePageAligned() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.INLINE, 4096);
    }

    @Test
    void separated() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.SEPARATED, null);
    }

    private enum Layout { INLINE, SEPARATED }

    private void check(int dim, Layout layout, Integer pageBytes) throws Exception {
        var provider = NativeTestSupport.requireNativeProvider();
        var vts = provider.getVectorTypeSupport();
        var random = new Random(dim * 31L + layout.ordinal());
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < N; i++) vectors.add(randomVector(vts, random, dim));
        var ravv = new ListRandomAccessVectorValues(vectors, dim);
        Path path = directory.resolve(layout + "-" + dim + "-" + pageBytes);
        try (var builder = new GraphIndexBuilder(ravv, VectorSimilarityFunction.EUCLIDEAN, 8, 30, 1.2f, 1.2f, false)) {
            var graph = builder.build(ravv);
            var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, path);
            if (pageBytes != null) writerBuilder.withPageAlignment(pageBytes);
            FeatureId id = layout == Layout.INLINE ? FeatureId.INLINE_VECTORS : FeatureId.SEPARATED_VECTORS;
            writerBuilder.with(layout == Layout.INLINE ? new InlineVectors(dim) : new SeparatedVectors(dim, 0L));
            try (var writer = writerBuilder.build()) {
                writer.write(Feature.singleStateFactory(id, node -> new InlineVectors.State(ravv.getVector(node))));
            }
        }
        try (var readers = new MemorySegmentReader.Supplier(path);
             var index = OnDiskGraphIndex.load(readers);
             var view = (OnDiskGraphIndex.View) index.getView()) {
            String where = layout + ", dimension " + dim + ", pageBytes " + pageBytes;
            assertTrue(scoresInPlace(index, view), where + ": the native provider did not score in place");
            int[] nodes = new int[40];
            float[] got = new float[nodes.length + 2];
            checkPanama(index, view, vectors, random, where);
            for (var vsf : FUNCTIONS) {
                for (int trial = 0; trial < 20; trial++) {
                    var q = randomVector(vts, random, dim);
                    int count = random.nextInt(nodes.length + 1);
                    for (int i = 0; i < count; i++) nodes[i] = random.nextInt(N);
                    if (trial == 0) { count = 2; nodes[0] = 0; nodes[1] = N - 1; }   // the first and last records
                    Arrays.fill(got, Float.NaN);
                    view.similarityTo(q, vsf, nodes, count, got);
                    for (int i = 0; i < count; i++) {
                        float want = vsf.compare(q, vectors.get(nodes[i]));
                        int at = i;
                        assertEquals(Float.floatToRawIntBits(want), Float.floatToRawIntBits(got[i]),
                                () -> where + ", " + vsf + ", node " + nodes[at]);
                    }
                }
            }
        }
    }

    /** Panama22VectorUtilSupport, reading the same mapped graph in place, against its own pair-by-pair scores. */
    private static void checkPanama(OnDiskGraphIndex index, OnDiskGraphIndex.View view, List<VectorFloat<?>> vectors,
                                    Random random, String where) throws Exception {
        var panama = new Panama22VectorUtilSupport();
        var heap = new ArrayVectorProvider();
        var layout = (VectorBlockLayout) field(OnDiskGraphIndex.class, "fullVectorLayout").get(index);
        var reader = (io.github.jbellis.jvector.disk.RandomAccessReader) field(OnDiskGraphIndex.View.class, "reader").get(view);
        int dim = layout.dimension();
        var copies = new ArrayList<VectorFloat<?>>();
        for (var v : vectors) copies.add(heap.createFloatVector(((MemorySegmentVectorFloat) v).array().clone()));
        int[] nodes = new int[40];
        float[] got = new float[nodes.length];
        for (var vsf : FUNCTIONS) {
            for (int trial = 0; trial < 20; trial++) {
                var q = heap.createFloatVector(dim);
                for (int k = 0; k < dim; k++) q.set(k, (float) random.nextGaussian());
                int count = random.nextInt(nodes.length + 1);
                for (int i = 0; i < count; i++) nodes[i] = random.nextInt(N);
                assertTrue(panama.similarityInPlace(vsf, q, reader, layout, nodes, count, got), where + ": Panama did not score in place");
                for (int i = 0; i < count; i++) {
                    var t = copies.get(nodes[i]);
                    float want = vsf == VectorSimilarityFunction.DOT_PRODUCT ? panama.dotProduct(q, t)
                            : vsf == VectorSimilarityFunction.COSINE ? panama.cosine(q, t) : panama.squareDistance(q, t);
                    int at = i;
                    assertEquals(Float.floatToRawIntBits(want), Float.floatToRawIntBits(got[i]),
                            () -> "Panama, " + where + ", " + vsf + ", node " + nodes[at]);
                }
            }
        }
    }

    private static java.lang.reflect.Field field(Class<?> type, String name) throws Exception {
        var f = type.getDeclaredField(name);
        f.setAccessible(true);
        return f;
    }

    /** Whether the view's bulk scoring goes through the in-place kernels: score node 0 through them directly. */
    private static boolean scoresInPlace(OnDiskGraphIndex index, OnDiskGraphIndex.View view) throws Exception {
        var layoutField = OnDiskGraphIndex.class.getDeclaredField("fullVectorLayout");
        layoutField.setAccessible(true);
        var readerField = OnDiskGraphIndex.View.class.getDeclaredField("reader");
        readerField.setAccessible(true);
        var layout = (VectorBlockLayout) layoutField.get(index);
        var q = view.getVector(0);
        return layout != null && VectorUtil.similarityInPlace(VectorSimilarityFunction.DOT_PRODUCT, q,
                (io.github.jbellis.jvector.disk.RandomAccessReader) readerField.get(view), layout, new int[]{0}, 1, new float[1]);
    }

    private static VectorFloat<?> randomVector(io.github.jbellis.jvector.vector.types.VectorTypeSupport vts, Random random, int length) {
        var v = vts.createFloatVector(length);
        for (int i = 0; i < length; i++) v.set(i, (float) (random.nextGaussian() * Math.pow(10, random.nextInt(5) - 2)));
        return v;
    }
}
