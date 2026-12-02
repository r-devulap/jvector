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

import io.github.jbellis.jvector.vector.cnative.NativeSimdOps;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.jupiter.api.Test;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The gather kernels (one downcall per list of vectors stored in one block) must return exactly the bits of the
 * single-pair kernels for every length, count, block layout and byte order: four-target passes, pairs, a lone last
 * target, and the short capped paths. Run under JVECTOR_MAX_ISA=avx2 / sse42 as well to cover the tiers without
 * four-target loops.
 */
class NativeGatherScoringTest {
    private static final int[] LENGTHS = IntStream.concat(IntStream.rangeClosed(1, 40),
            IntStream.of(63, 64, 65, 127, 128, 129, 255, 768, 1023, 1024, 1536)).toArray();
    private static final int[] COUNTS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 32};
    private static final int VECTORS = 37;
    private static final float SENTINEL = Float.intBitsToFloat(0x7fc0beef);

    /** Where vectors sit in a block: as GatherImpl's VectorBlock reads them. */
    private record Layout(String name, long baseOffset, int perGroup, int extraRecordBytes, int groupPadding, ByteOrder order) {
        long recordBytes(int dim) { return (long) dim * Float.BYTES + extraRecordBytes; }
        long groupBytes(int dim) { return perGroup * recordBytes(dim) + groupPadding; }
        long offset(int dim, int node) { return baseOffset + node / perGroup * groupBytes(dim) + node % perGroup * recordBytes(dim); }
    }

    private static final Layout[] LAYOUTS = {
            new Layout("packed, native order", 0, 1, 0, 0, ByteOrder.nativeOrder()),
            new Layout("strided records, big-endian, unaligned", 7, 1, 13, 0, ByteOrder.BIG_ENDIAN),
            new Layout("page-like groups, big-endian", 5, 3, 12, 20, ByteOrder.BIG_ENDIAN),
            new Layout("page-like groups, native order", 3, 4, 8, 6, ByteOrder.nativeOrder()),
    };

    private interface Single { float score(VectorUtilSupport s, VectorFloat<?> a, VectorFloat<?> b); }
    private interface Gather { void score(MemorySegment q, MemorySegment base, long baseOffset, long perGroup, long groupBytes,
                                          long recordBytes, int bigEndian, MemorySegment nodes, long count, long dim, MemorySegment out); }

    @Test
    void dotProductMatchesSinglePairBits() {
        check("dotProduct", VectorUtilSupport::dotProduct, NativeSimdOps::dot_product_f32_gather);
    }

    @Test
    void cosineMatchesSinglePairBits() {
        check("cosine", VectorUtilSupport::cosine, NativeSimdOps::cosine_f32_gather);
    }

    @Test
    void squareDistanceMatchesSinglePairBits() {
        check("squareDistance", VectorUtilSupport::squareDistance, NativeSimdOps::euclidean_f32_gather);
    }

    private static void check(String name, Single single, Gather gather) {
        var provider = NativeTestSupport.requireNativeProvider();
        var support = provider.getVectorUtilSupport();
        var vts = provider.getVectorTypeSupport();
        var random = new Random(866);
        for (var layout : LAYOUTS) {
            for (int dim : LENGTHS) {
                var vectors = new VectorFloat<?>[VECTORS];
                for (int n = 0; n < VECTORS; n++) vectors[n] = randomVector(vts, random, dim);
                byte[] block = write(layout, dim, vectors);
                var q = randomVector(vts, random, dim);
                for (int count : COUNTS) {
                    int[] nodes = new int[count + 1];   // one spare: the kernel must stop at count
                    for (int i = 0; i < nodes.length; i++) nodes[i] = random.nextInt(VECTORS);
                    float[] out = new float[count + 3];
                    Arrays.fill(out, SENTINEL);
                    gather.score(MemorySegment.ofArray(((MemorySegmentVectorFloat) q).array()), MemorySegment.ofArray(block),
                            layout.baseOffset(), layout.perGroup(), layout.groupBytes(dim), layout.recordBytes(dim),
                            layout.order() == ByteOrder.BIG_ENDIAN ? 1 : 0, MemorySegment.ofArray(nodes), count, dim,
                            MemorySegment.ofArray(out));
                    for (int i = 0; i < count; i++) {
                        int at = i;
                        assertEquals(Float.floatToRawIntBits(single.score(support, q, vectors[nodes[i]])), Float.floatToRawIntBits(out[i]),
                                () -> name + ", " + layout.name() + ", length " + dim + ", count " + count + ", target " + at);
                    }
                    for (int i = count; i < out.length; i++) {
                        assertEquals(Float.floatToRawIntBits(SENTINEL), Float.floatToRawIntBits(out[i]),
                                name + ", " + layout.name() + ", length " + dim + ", count " + count + ": wrote past count");
                    }
                }
            }
        }
    }

    /** The vectors laid out as {@code layout} places them, with junk bytes in every gap. */
    private static byte[] write(Layout layout, int dim, VectorFloat<?>[] vectors) {
        int size = Math.toIntExact(layout.offset(dim, vectors.length) + layout.groupBytes(dim));
        byte[] block = new byte[size];
        Arrays.fill(block, (byte) 0x5a);
        var buffer = ByteBuffer.wrap(block).order(layout.order());
        for (int n = 0; n < vectors.length; n++) {
            int at = Math.toIntExact(layout.offset(dim, n));
            for (int k = 0; k < dim; k++) buffer.putFloat(at + k * Float.BYTES, vectors[n].get(k));
        }
        return block;
    }

    private static VectorFloat<?> randomVector(io.github.jbellis.jvector.vector.types.VectorTypeSupport vts, Random random, int length) {
        var v = vts.createFloatVector(length);
        // a wide spread of magnitudes, so a change in the order of accumulation would show up in the low bits
        for (int i = 0; i < length; i++) v.set(i, (float) (random.nextGaussian() * Math.pow(10, random.nextInt(7) - 3)));
        return v;
    }
}
