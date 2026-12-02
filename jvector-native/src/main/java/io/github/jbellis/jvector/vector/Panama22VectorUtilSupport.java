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
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.FloatArray;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;

/**
 * The Panama support on JDK 22 and later, where off-heap memory is final: PQ decoding for diversity scoring writes into
 * 64-byte-aligned off-heap rows, so the row comparisons' vector loads never split cache lines (heap arrays are aligned
 * only by chance). Uses no native code; {@link NativeVectorUtilSupport} extends it.
 */
class Panama22VectorUtilSupport extends PanamaVectorUtilSupport {
    private static final VectorSpecies<Float> DO_S256 = FloatVector.SPECIES_256, DO_S128 = FloatVector.SPECIES_128,
            // At most 512 bits: a row comparison step loads four vectors, and rows are padded to 64 floats.
            DO_SP = FloatVector.SPECIES_PREFERRED.vectorBitSize() > 512 ? FloatVector.SPECIES_512 : FloatVector.SPECIES_PREFERRED;
    // Every vector value states its exact class, so stores keep their intrinsic in every JVM.
    private static final Class<?> DO_C256 = DO_S256.vectorType(), DO_C128 = DO_S128.vectorType(), DO_CP = DO_SP.vectorType();
    private static final ByteOrder DO_LE = ByteOrder.LITTLE_ENDIAN;
    // Codes that are not heap byte arrays are copied here first (a code is one byte per subspace).
    private static final ThreadLocal<byte[]> CODE = ThreadLocal.withInitial(() -> new byte[256]);

    /** PanamaVectorizationProvider creates this reflectively, from the same package, on JDK 22 and later. */
    Panama22VectorUtilSupport() {}

    @Override
    public Object pqDecodeScratch(int floats) {
        return Arena.ofAuto().allocate(4L * floats, 64);
    }

    @Override
    public float pqDecode(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                          ByteSequence<?> code, int codeOffset, Object scratch, int offset) {
        float[] cb = ((FloatArray) codebooks).array();
        byte[] c = codeArray(code, codeOffset, subspaces);
        int co = c == code.get() ? code.offset() + codeOffset : 0;
        MemorySegment s = (MemorySegment) scratch;
        long dst = 4L * offset;
        if (width == 4) return decode4(cb, clusterCount, subspaces, c, co, s, dst);
        if (width != 6 && !DECODE_WIDE) return decodeNarrow(cb, clusterCount, width, subspaces, c, co, s, dst);
        if (width == 8) return decode8(cb, clusterCount, subspaces, c, co, s, dst);
        if (width == 12) return decode12(cb, clusterCount, subspaces, c, co, s, dst);
        return decode6(cb, clusterCount, subspaces, c, co, s, dst);
    }

    @Override
    public float pqDecodeAndCompare(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                                    ByteSequence<?> code, int codeOffset, Object scratch, int offset,
                                    int otherOffset, float[] result) {
        float[] cb = ((FloatArray) codebooks).array();
        byte[] c = codeArray(code, codeOffset, subspaces);
        int co = c == code.get() ? code.offset() + codeOffset : 0;
        MemorySegment s = (MemorySegment) scratch;
        long dst = 4L * offset, other = 4L * otherOffset;
        if (width == 4) return decodeDot4(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        if (width != 6 && !DECODE_WIDE) return decodeDotNarrow(cb, clusterCount, width, subspaces, c, co, s, dst, other, result);
        if (width == 8) return decodeDot8(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        if (width == 12) return decodeDot12(cb, clusterCount, subspaces, c, co, s, dst, other, result);
        return decodeDot6(cb, clusterCount, subspaces, c, co, s, dst, other, result);
    }

    @Override
    public float pqScratchDot(Object scratch, int offset1, int offset2, int length) {
        assert (length & 63) == 0 : length;
        return rowDot((MemorySegment) scratch, 4L * offset1, 4L * offset2, length);
    }

    @Override
    public void pqScratchClear(Object scratch, int offset, int length) {
        var s = (MemorySegment) scratch;
        for (long b = 4L * offset, end = b + 4L * length; b < end; b += 4) s.set(ValueLayout.JAVA_FLOAT, b, 0f);
    }

    @Override
    public float pqScratchSquareDistance(Object scratch, int offset1, int offset2, int length) {
        assert (length & 63) == 0 : length;
        return rowSquareDistance((MemorySegment) scratch, 4L * offset1, 4L * offset2, length);
    }

    /** The code's own array when it is one, else its bytes copied into a per-thread array from index 0. */
    private static byte[] codeArray(ByteSequence<?> code, int offset, int subspaces) {
        if (code.get() instanceof byte[]) return (byte[]) code.get();
        byte[] bytes = CODE.get();
        if (bytes.length < subspaces) CODE.set(bytes = new byte[subspaces]);
        MemorySegment.copy((MemorySegment) code.get(), ValueLayout.JAVA_BYTE, code.offset() + offset, bytes, 0, subspaces);
        return bytes;
    }

    private static float decode8(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), n1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 8) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            FloatVector y = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + k * 8 + Byte.toUnsignedInt(c[co + i + 1]) * 8));
            y.intoMemorySegment(s, dst + 32L * i + 32L, DO_LE);
            n1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, y, n1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
        }
        return n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot8(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nb, float[] out) {
        FloatVector n0 = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), n1 = n0, d0 = n0, d1 = n0, q0 = n0, q1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 8) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i, DO_LE));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, q0));
            FloatVector y = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + k * 8 + Byte.toUnsignedInt(c[co + i + 1]) * 8));
            FloatVector v = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i + 32L, DO_LE));
            y.intoMemorySegment(s, dst + 32L * i + 32L, DO_LE);
            FloatVector f = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.SUB, v));
            n1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, y, n1));
            d1 = (FloatVector) DO_C256.cast(y.lanewise(VectorOperators.FMA, v, d1));
            q1 = (FloatVector) DO_C256.cast(f.lanewise(VectorOperators.FMA, f, q1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, b + Byte.toUnsignedInt(c[co + i]) * 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, nb + 32L * i, DO_LE));
            x.intoMemorySegment(s, dst + 32L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, q0));
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).reduceLanes(VectorOperators.ADD);
    }

    private static float decode4(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 4) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + k * 4 + Byte.toUnsignedInt(c[co + i + 1]) * 4));
            y.intoMemorySegment(s, dst + 16L * i + 16L, DO_LE);
            n1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, n1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
        }
        return n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot4(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nb, float[] out) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, d0 = n0, d1 = n0, q0 = n0, q1 = n0;
        int i = 0, b = 0;
        for (; i + 2 <= m; i += 2, b += 2 * k * 4) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i, DO_LE));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C128.cast(e.lanewise(VectorOperators.FMA, e, q0));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + k * 4 + Byte.toUnsignedInt(c[co + i + 1]) * 4));
            FloatVector v = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i + 16L, DO_LE));
            y.intoMemorySegment(s, dst + 16L * i + 16L, DO_LE);
            FloatVector f = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.SUB, v));
            n1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, n1));
            d1 = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, v, d1));
            q1 = (FloatVector) DO_C128.cast(f.lanewise(VectorOperators.FMA, f, q1));
        }
        if (i < m) {
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, b + Byte.toUnsignedInt(c[co + i]) * 4));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, nb + 16L * i, DO_LE));
            x.intoMemorySegment(s, dst + 16L * i, DO_LE);
            FloatVector e = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            n0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, n0));
            d0 = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, d0));
            q0 = (FloatVector) DO_C128.cast(e.lanewise(VectorOperators.FMA, e, q0));
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).reduceLanes(VectorOperators.ADD);
    }

    /** 8 or 12 floats per subspace in 128-bit parts, for hardware without 256-bit vectors (see DECODE_WIDE). */
    private static float decodeNarrow(float[] cb, int k, int w, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, n2 = n0;
        boolean third = w == 12;
        for (int i = 0, b = 0; i < m; i++, b += k * w) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * w;
            long d = dst + 4L * w * i;
            FloatVector x0 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector x1 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 4));
            x0.intoMemorySegment(s, d, DO_LE);
            x1.intoMemorySegment(s, d + 16L, DO_LE);
            n0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, x0, n0));
            n1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, x1, n1));
            if (third) {
                FloatVector x2 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
                x2.intoMemorySegment(s, d + 32L, DO_LE);
                n2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, x2, n2));
            }
        }
        return n0.lanewise(VectorOperators.ADD, n1).lanewise(VectorOperators.ADD, n2).reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDotNarrow(float[] cb, int k, int w, int m, byte[] c, int co, MemorySegment s, long dst, long nbo,
                                         float[] out) {
        FloatVector n0 = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), n1 = n0, n2 = n0;
        FloatVector d0 = n0, d1 = n0, d2 = n0, q0 = n0, q1 = n0, q2 = n0;
        boolean third = w == 12;
        for (int i = 0, b = 0; i < m; i++, b += k * w) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * w;
            long d = dst + 4L * w * i, o = nbo + 4L * w * i;
            FloatVector x0 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector x1 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 4));
            FloatVector u0 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o, DO_LE));
            FloatVector u1 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 16L, DO_LE));
            x0.intoMemorySegment(s, d, DO_LE);
            x1.intoMemorySegment(s, d + 16L, DO_LE);
            FloatVector e0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.SUB, u0));
            FloatVector e1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.SUB, u1));
            n0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, x0, n0));
            n1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, x1, n1));
            d0 = (FloatVector) DO_C128.cast(x0.lanewise(VectorOperators.FMA, u0, d0));
            d1 = (FloatVector) DO_C128.cast(x1.lanewise(VectorOperators.FMA, u1, d1));
            q0 = (FloatVector) DO_C128.cast(e0.lanewise(VectorOperators.FMA, e0, q0));
            q1 = (FloatVector) DO_C128.cast(e1.lanewise(VectorOperators.FMA, e1, q1));
            if (third) {
                FloatVector x2 = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
                FloatVector u2 = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 32L, DO_LE));
                x2.intoMemorySegment(s, d + 32L, DO_LE);
                FloatVector e2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.SUB, u2));
                n2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, x2, n2));
                d2 = (FloatVector) DO_C128.cast(x2.lanewise(VectorOperators.FMA, u2, d2));
                q2 = (FloatVector) DO_C128.cast(e2.lanewise(VectorOperators.FMA, e2, q2));
            }
        }
        out[0] = n0.lanewise(VectorOperators.ADD, n1).lanewise(VectorOperators.ADD, n2).reduceLanes(VectorOperators.ADD);
        out[1] = q0.lanewise(VectorOperators.ADD, q1).lanewise(VectorOperators.ADD, q2).reduceLanes(VectorOperators.ADD);
        return d0.lanewise(VectorOperators.ADD, d1).lanewise(VectorOperators.ADD, d2).reduceLanes(VectorOperators.ADD);
    }

    private static float decode12(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector na = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256));
        FloatVector nb = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128));
        for (int i = 0, b = 0; i < m; i++, b += k * 12) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 12;
            long d = dst + 48L * i;
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, src));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
            x.intoMemorySegment(s, d, DO_LE);
            y.intoMemorySegment(s, d + 32L, DO_LE);
            na = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, na));
            nb = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, nb));
        }
        return na.reduceLanes(VectorOperators.ADD) + nb.reduceLanes(VectorOperators.ADD);
    }

    private static float decodeDot12(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nbo, float[] out) {
        FloatVector na = (FloatVector) DO_C256.cast(FloatVector.zero(DO_S256)), da = na, qa = na;
        FloatVector nb = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), db = nb, qb = nb;
        for (int i = 0, b = 0; i < m; i++, b += k * 12) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 12;
            long d = dst + 48L * i, o = nbo + 48L * i;
            FloatVector x = (FloatVector) DO_C256.cast(FloatVector.fromArray(DO_S256, cb, src));
            FloatVector y = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src + 8));
            FloatVector u = (FloatVector) DO_C256.cast(FloatVector.fromMemorySegment(DO_S256, s, o, DO_LE));
            FloatVector v = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o + 32L, DO_LE));
            x.intoMemorySegment(s, d, DO_LE);
            y.intoMemorySegment(s, d + 32L, DO_LE);
            FloatVector e = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.SUB, u));
            FloatVector f = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.SUB, v));
            na = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, x, na));
            nb = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, y, nb));
            da = (FloatVector) DO_C256.cast(x.lanewise(VectorOperators.FMA, u, da));
            db = (FloatVector) DO_C128.cast(y.lanewise(VectorOperators.FMA, v, db));
            qa = (FloatVector) DO_C256.cast(e.lanewise(VectorOperators.FMA, e, qa));
            qb = (FloatVector) DO_C128.cast(f.lanewise(VectorOperators.FMA, f, qb));
        }
        out[0] = na.reduceLanes(VectorOperators.ADD) + nb.reduceLanes(VectorOperators.ADD);
        out[1] = qa.reduceLanes(VectorOperators.ADD) + qb.reduceLanes(VectorOperators.ADD);
        return da.reduceLanes(VectorOperators.ADD) + db.reduceLanes(VectorOperators.ADD);
    }

    private static float decode6(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst) {
        FloatVector na = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128));
        float ns = 0;
        for (int i = 0, b = 0; i < m; i++, b += k * 6) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 6;
            long d = dst + 24L * i;
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            x.intoMemorySegment(s, d, DO_LE);
            na = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, na));
            float e = cb[src + 4], f = cb[src + 5];
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 16L, e);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 20L, f);
            ns += e * e + f * f;
        }
        return na.reduceLanes(VectorOperators.ADD) + ns;
    }

    private static float decodeDot6(float[] cb, int k, int m, byte[] c, int co, MemorySegment s, long dst, long nbo, float[] out) {
        FloatVector na = (FloatVector) DO_C128.cast(FloatVector.zero(DO_S128)), da = na, qa = na;
        float ns = 0, ds = 0, qs = 0;
        for (int i = 0, b = 0; i < m; i++, b += k * 6) {
            int src = b + Byte.toUnsignedInt(c[co + i]) * 6;
            long d = dst + 24L * i, o = nbo + 24L * i;
            FloatVector x = (FloatVector) DO_C128.cast(FloatVector.fromArray(DO_S128, cb, src));
            FloatVector u = (FloatVector) DO_C128.cast(FloatVector.fromMemorySegment(DO_S128, s, o, DO_LE));
            x.intoMemorySegment(s, d, DO_LE);
            FloatVector g = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.SUB, u));
            na = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, x, na));
            da = (FloatVector) DO_C128.cast(x.lanewise(VectorOperators.FMA, u, da));
            qa = (FloatVector) DO_C128.cast(g.lanewise(VectorOperators.FMA, g, qa));
            float e = cb[src + 4], f = cb[src + 5];
            float ue = s.get(ValueLayout.JAVA_FLOAT_UNALIGNED, o + 16L), uf = s.get(ValueLayout.JAVA_FLOAT_UNALIGNED, o + 20L);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 16L, e);
            s.set(ValueLayout.JAVA_FLOAT_UNALIGNED, d + 20L, f);
            ns += e * e + f * f;
            ds += e * ue + f * uf;
            qs += (e - ue) * (e - ue) + (f - uf) * (f - uf);
        }
        out[0] = na.reduceLanes(VectorOperators.ADD) + ns;
        out[1] = qa.reduceLanes(VectorOperators.ADD) + qs;
        return da.reduceLanes(VectorOperators.ADD) + ds;
    }

    private static float rowDot(MemorySegment s, long ao, long bo, int n) {
        FloatVector s0 = (FloatVector) DO_CP.cast(FloatVector.zero(DO_SP)), s1 = s0, s2 = s0, s3 = s0;
        long l = 4L * DO_SP.length();
        long end = 4L * n;
        for (long i = 0; i < end; i += 4 * l) {
            FloatVector a0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i, DO_LE));
            FloatVector b0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i, DO_LE));
            FloatVector a1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 1 * l, DO_LE));
            FloatVector b1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 1 * l, DO_LE));
            FloatVector a2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 2 * l, DO_LE));
            FloatVector b2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 2 * l, DO_LE));
            FloatVector a3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 3 * l, DO_LE));
            FloatVector b3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 3 * l, DO_LE));
            s0 = (FloatVector) DO_CP.cast(a0.lanewise(VectorOperators.FMA, b0, s0));
            s1 = (FloatVector) DO_CP.cast(a1.lanewise(VectorOperators.FMA, b1, s1));
            s2 = (FloatVector) DO_CP.cast(a2.lanewise(VectorOperators.FMA, b2, s2));
            s3 = (FloatVector) DO_CP.cast(a3.lanewise(VectorOperators.FMA, b3, s3));
        }
        return s0.lanewise(VectorOperators.ADD, s1).lanewise(VectorOperators.ADD, s2.lanewise(VectorOperators.ADD, s3)).reduceLanes(VectorOperators.ADD);
    }

    private static float rowSquareDistance(MemorySegment s, long ao, long bo, int n) {
        FloatVector s0 = (FloatVector) DO_CP.cast(FloatVector.zero(DO_SP)), s1 = s0, s2 = s0, s3 = s0;
        long l = 4L * DO_SP.length();
        long end = 4L * n;
        for (long i = 0; i < end; i += 4 * l) {
            FloatVector a0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i, DO_LE));
            FloatVector b0 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i, DO_LE));
            FloatVector a1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 1 * l, DO_LE));
            FloatVector b1 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 1 * l, DO_LE));
            FloatVector a2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 2 * l, DO_LE));
            FloatVector b2 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 2 * l, DO_LE));
            FloatVector a3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, ao + i + 3 * l, DO_LE));
            FloatVector b3 = (FloatVector) DO_CP.cast(FloatVector.fromMemorySegment(DO_SP, s, bo + i + 3 * l, DO_LE));
            FloatVector e0 = (FloatVector) DO_CP.cast(a0.lanewise(VectorOperators.SUB, b0));
            s0 = (FloatVector) DO_CP.cast(e0.lanewise(VectorOperators.FMA, e0, s0));
            FloatVector e1 = (FloatVector) DO_CP.cast(a1.lanewise(VectorOperators.SUB, b1));
            s1 = (FloatVector) DO_CP.cast(e1.lanewise(VectorOperators.FMA, e1, s1));
            FloatVector e2 = (FloatVector) DO_CP.cast(a2.lanewise(VectorOperators.SUB, b2));
            s2 = (FloatVector) DO_CP.cast(e2.lanewise(VectorOperators.FMA, e2, s2));
            FloatVector e3 = (FloatVector) DO_CP.cast(a3.lanewise(VectorOperators.SUB, b3));
            s3 = (FloatVector) DO_CP.cast(e3.lanewise(VectorOperators.FMA, e3, s3));
        }
        return s0.lanewise(VectorOperators.ADD, s1).lanewise(VectorOperators.ADD, s2.lanewise(VectorOperators.ADD, s3)).reduceLanes(VectorOperators.ADD);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Scoring stored vectors in place
    //
    // On a memory-mapped on-disk graph (MemorySegmentReader) the vectors are read straight from the mapping, four
    // targets per pass, instead of being copied into heap arrays first. Each loop below is the heap bulk kernel of
    // PanamaVectorUtilSupport (dotProduct4, squareDistance4, cosine4) with its target loads reading the mapping, so
    // every score equals the one the two-argument method returns, as the heap bulk methods' scores do. Targets those
    // kernels would not take (vectors too short for them, and the last count % 4) are read into a scratch vector and
    // scored pair by pair, as the heap bulk methods score them.
    // ---------------------------------------------------------------------------------------------------------------

    private static final VectorSpecies<Float> IP_S = FloatVector.SPECIES_PREFERRED;
    private static final ValueLayout.OfFloat BE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.BIG_ENDIAN);
    private static final ValueLayout.OfFloat NATIVE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.nativeOrder());
    private static final ThreadLocal<float[][]> IP_SCRATCH = ThreadLocal.withInitial(() -> new float[1][0]);

    /**
     * The mapping {@code reader} reads, when every vector of {@code nodes[0..count)} lies inside it; otherwise null.
     * Offsets grow with the ordinal, so the smallest and largest ordinals bound every vector.
     */
    static MemorySegment mappedBlock(RandomAccessReader reader, VectorBlockLayout layout, int[] nodes, int count) {
        if (!(reader instanceof MemorySegmentReader mapped)) {
            return null;
        }
        MemorySegment block = mapped.segment();
        int min = Integer.MAX_VALUE, max = -1;
        for (int i = 0; i < count; i++) {
            min = Math.min(min, nodes[i]);
            max = Math.max(max, nodes[i]);
        }
        if (count > 0 && (min < 0 || layout.offset(max) + (long) layout.dimension() * Float.BYTES > block.byteSize())) {
            return null;
        }
        return block;
    }

    @Override
    public boolean similarityInPlace(VectorSimilarityFunction vsf, VectorFloat<?> q, RandomAccessReader reader,
                                     VectorBlockLayout layout, int[] nodes, int count, float[] results) {
        MemorySegment block = mappedBlock(reader, layout, nodes, count);
        if (block == null) {
            return false;
        }
        float[] qa = ((FloatArray) q).array();
        int length = qa.length;
        ValueLayout.OfFloat floats = layout.bigEndian() ? BE_FLOAT : NATIVE_FLOAT;
        ByteOrder order = floats.order();
        // the lengths the heap bulk methods send through their four-target kernels
        boolean four;
        switch (vsf) {
            case DOT_PRODUCT: four = length >= 2 * IP_S.length(); break;
            case EUCLIDEAN: four = length > IP_S.length(); break;
            case COSINE: four = true; break;
            default: return false;
        }
        int i = 0;
        if (four) {
            for (; i + 4 <= count; i += 4) {
                long o0 = layout.offset(nodes[i]), o1 = layout.offset(nodes[i + 1]);
                long o2 = layout.offset(nodes[i + 2]), o3 = layout.offset(nodes[i + 3]);
                switch (vsf) {
                    case DOT_PRODUCT: dotProduct4(qa, block, o0, o1, o2, o3, order, floats, length, results, i); break;
                    case EUCLIDEAN: squareDistance4(qa, block, o0, o1, o2, o3, order, floats, length, results, i); break;
                    default: cosine4(qa, block, o0, o1, o2, o3, order, floats, length, results, i); break;
                }
            }
        }
        if (i < count) {
            float[][] holder = IP_SCRATCH.get();
            if (holder[0].length != length) holder[0] = new float[length];
            var target = new ArrayVectorFloat(holder[0]);
            for (; i < count; i++) {
                MemorySegment.copy(block, floats, layout.offset(nodes[i]), holder[0], 0, length);
                switch (vsf) {
                    case DOT_PRODUCT: results[i] = dotProduct(q, target); break;
                    case EUCLIDEAN: results[i] = squareDistance(q, target); break;
                    default: results[i] = cosine(q, target); break;
                }
            }
        }
        return true;
    }

    /** PanamaVectorUtilSupport.dotProduct4, its targets read from {@code block} at {@code o0..o3}. */
    private static void dotProduct4(float[] q, MemorySegment block, long o0, long o1, long o2, long o3, ByteOrder order,
                                    ValueLayout.OfFloat floats, int length, float[] results, int at) {
        int vectorLength = IP_S.length();
        var e0 = FloatVector.zero(IP_S);
        var e1 = e0; var e2 = e0; var e3 = e0;
        var o0v = e0; var o1v = e0; var o2v = e0; var o3v = e0;
        int i = 0;
        for (; i + 2 * vectorLength <= length; i += 2 * vectorLength) {
            long b = 4L * i, c = 4L * (i + vectorLength);
            var a = FloatVector.fromArray(IP_S, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o0 + b, order), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o1 + b, order), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o2 + b, order), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o3 + b, order), e3);
            a = FloatVector.fromArray(IP_S, q, i + vectorLength);
            o0v = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o0 + c, order), o0v);
            o1v = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o1 + c, order), o1v);
            o2v = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o2 + c, order), o2v);
            o3v = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o3 + c, order), o3v);
        }
        e0 = e0.lanewise(VectorOperators.ADD, o0v); e1 = e1.lanewise(VectorOperators.ADD, o1v);
        e2 = e2.lanewise(VectorOperators.ADD, o2v); e3 = e3.lanewise(VectorOperators.ADD, o3v);
        if (i + vectorLength <= length) {
            long b = 4L * i;
            var a = FloatVector.fromArray(IP_S, q, i);
            e0 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o0 + b, order), e0);
            e1 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o1 + b, order), e1);
            e2 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o2 + b, order), e2);
            e3 = a.lanewise(VectorOperators.FMA, FloatVector.fromMemorySegment(IP_S, block, o3 + b, order), e3);
            i += vectorLength;
        }
        float tail0 = 0, tail1 = 0, tail2 = 0, tail3 = 0;
        for (; i < length; i++) {
            float a = q[i];
            long b = 4L * i;
            tail0 += a * block.get(floats, o0 + b);
            tail1 += a * block.get(floats, o1 + b);
            tail2 += a * block.get(floats, o2 + b);
            tail3 += a * block.get(floats, o3 + b);
        }
        results[at] = e0.reduceLanes(VectorOperators.ADD) + tail0;
        results[at + 1] = e1.reduceLanes(VectorOperators.ADD) + tail1;
        results[at + 2] = e2.reduceLanes(VectorOperators.ADD) + tail2;
        results[at + 3] = e3.reduceLanes(VectorOperators.ADD) + tail3;
    }

    /** PanamaVectorUtilSupport.squareDistance4, its targets read from {@code block} at {@code o0..o3}. */
    private static void squareDistance4(float[] q, MemorySegment block, long o0, long o1, long o2, long o3, ByteOrder order,
                                        ValueLayout.OfFloat floats, int length, float[] results, int at) {
        var s0 = FloatVector.zero(IP_S);
        var s1 = s0; var s2 = s0; var s3 = s0;
        int vectorizedLength = IP_S.loopBound(length);
        int i = 0;
        for (; i < vectorizedLength; i += IP_S.length()) {
            long b = 4L * i;
            var a = FloatVector.fromArray(IP_S, q, i);
            var d0 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(IP_S, block, o0 + b, order));
            var d1 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(IP_S, block, o1 + b, order));
            var d2 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(IP_S, block, o2 + b, order));
            var d3 = a.lanewise(VectorOperators.SUB, FloatVector.fromMemorySegment(IP_S, block, o3 + b, order));
            s0 = d0.lanewise(VectorOperators.FMA, d0, s0);
            s1 = d1.lanewise(VectorOperators.FMA, d1, s1);
            s2 = d2.lanewise(VectorOperators.FMA, d2, s2);
            s3 = d3.lanewise(VectorOperators.FMA, d3, s3);
        }
        float r0 = s0.reduceLanes(VectorOperators.ADD);
        float r1 = s1.reduceLanes(VectorOperators.ADD);
        float r2 = s2.reduceLanes(VectorOperators.ADD);
        float r3 = s3.reduceLanes(VectorOperators.ADD);
        for (; i < length; i++) {
            float a = q[i];
            long b = 4L * i;
            var d0 = a - block.get(floats, o0 + b); r0 += d0 * d0;
            var d1 = a - block.get(floats, o1 + b); r1 += d1 * d1;
            var d2 = a - block.get(floats, o2 + b); r2 += d2 * d2;
            var d3 = a - block.get(floats, o3 + b); r3 += d3 * d3;
        }
        results[at] = r0;
        results[at + 1] = r1;
        results[at + 2] = r2;
        results[at + 3] = r3;
    }

    /** PanamaVectorUtilSupport.cosine4, its targets read from {@code block} at {@code o0..o3}. */
    private static void cosine4(float[] q, MemorySegment block, long o0, long o1, long o2, long o3, ByteOrder order,
                                ValueLayout.OfFloat floats, int length, float[] results, int at) {
        var qq = FloatVector.zero(IP_S);
        var s0 = qq; var s1 = qq; var s2 = qq; var s3 = qq;
        var n0 = qq; var n1 = qq; var n2 = qq; var n3 = qq;
        int vectorizedLength = IP_S.loopBound(length);
        for (int i = 0; i < vectorizedLength; i += IP_S.length()) {
            long b = 4L * i;
            var a = FloatVector.fromArray(IP_S, q, i);
            var b0 = FloatVector.fromMemorySegment(IP_S, block, o0 + b, order);
            var b1 = FloatVector.fromMemorySegment(IP_S, block, o1 + b, order);
            var b2 = FloatVector.fromMemorySegment(IP_S, block, o2 + b, order);
            var b3 = FloatVector.fromMemorySegment(IP_S, block, o3 + b, order);
            qq = a.lanewise(VectorOperators.FMA, a, qq);
            s0 = a.lanewise(VectorOperators.FMA, b0, s0); n0 = b0.lanewise(VectorOperators.FMA, b0, n0);
            s1 = a.lanewise(VectorOperators.FMA, b1, s1); n1 = b1.lanewise(VectorOperators.FMA, b1, n1);
            s2 = a.lanewise(VectorOperators.FMA, b2, s2); n2 = b2.lanewise(VectorOperators.FMA, b2, n2);
            s3 = a.lanewise(VectorOperators.FMA, b3, s3); n3 = b3.lanewise(VectorOperators.FMA, b3, n3);
        }
        float aMagnitude = qq.reduceLanes(VectorOperators.ADD);
        float sum0 = s0.reduceLanes(VectorOperators.ADD), b0Magnitude = n0.reduceLanes(VectorOperators.ADD);
        float sum1 = s1.reduceLanes(VectorOperators.ADD), b1Magnitude = n1.reduceLanes(VectorOperators.ADD);
        float sum2 = s2.reduceLanes(VectorOperators.ADD), b2Magnitude = n2.reduceLanes(VectorOperators.ADD);
        float sum3 = s3.reduceLanes(VectorOperators.ADD), b3Magnitude = n3.reduceLanes(VectorOperators.ADD);
        for (int i = vectorizedLength; i < length; i++) {
            float a = q[i];
            long b = 4L * i;
            float t0 = block.get(floats, o0 + b), t1 = block.get(floats, o1 + b);
            float t2 = block.get(floats, o2 + b), t3 = block.get(floats, o3 + b);
            aMagnitude += a * a;
            sum0 += a * t0; b0Magnitude += t0 * t0;
            sum1 += a * t1; b1Magnitude += t1 * t1;
            sum2 += a * t2; b2Magnitude += t2 * t2;
            sum3 += a * t3; b3Magnitude += t3 * t3;
        }
        results[at] = (float) (sum0 / Math.sqrt(aMagnitude * b0Magnitude));
        results[at + 1] = (float) (sum1 / Math.sqrt(aMagnitude * b1Magnitude));
        results[at + 2] = (float) (sum2 / Math.sqrt(aMagnitude * b2Magnitude));
        results[at + 3] = (float) (sum3 / Math.sqrt(aMagnitude * b3Magnitude));
    }
}
