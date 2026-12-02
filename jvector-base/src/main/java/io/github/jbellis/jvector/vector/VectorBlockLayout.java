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

/**
 * Where float vectors sit in a block of storage, so that they can be scored where they are
 * ({@link VectorUtilSupport#similarityInPlace}). The vector of ordinal {@code n} starts at
 * {@code baseOffset + n / perGroup * groupBytes + n % perGroup * recordBytes}: records of {@code recordBytes} are
 * packed {@code perGroup} to a group of {@code groupBytes}, which may end in padding (an on-disk graph aligned to
 * pages packs several records per page). A plain stride is {@code perGroup = 1} and {@code groupBytes = recordBytes}.
 * Floats are big-endian (jvector's on-disk order) or in the platform's native order.
 */
public final class VectorBlockLayout {
    private final long baseOffset;
    private final int perGroup;
    private final long groupBytes;
    private final long recordBytes;
    private final int dimension;
    private final boolean bigEndian;

    /**
     * @throws IllegalArgumentException if the layout is negative or empty, or a record cannot hold a vector, or the
     *         records of a group do not fit in it
     */
    public VectorBlockLayout(long baseOffset, int perGroup, long groupBytes, long recordBytes, int dimension, boolean bigEndian) {
        if (baseOffset < 0 || perGroup < 1 || dimension < 1) {
            throw new IllegalArgumentException("invalid layout: baseOffset " + baseOffset + ", perGroup " + perGroup + ", dimension " + dimension);
        }
        if (recordBytes < (long) dimension * Float.BYTES || groupBytes < perGroup * recordBytes) {
            throw new IllegalArgumentException("records of " + recordBytes + " bytes, " + perGroup + " per " + groupBytes
                    + "-byte group, cannot hold vectors of dimension " + dimension);
        }
        this.baseOffset = baseOffset;
        this.perGroup = perGroup;
        this.groupBytes = groupBytes;
        this.recordBytes = recordBytes;
        this.dimension = dimension;
        this.bigEndian = bigEndian;
    }

    /** A plain stride of vectors, {@code strideBytes} apart from {@code baseOffset}. */
    public static VectorBlockLayout strided(long baseOffset, long strideBytes, int dimension, boolean bigEndian) {
        return new VectorBlockLayout(baseOffset, 1, strideBytes, strideBytes, dimension, bigEndian);
    }

    /** Offset of the vector of {@code ordinal}, which must not be negative. */
    public long offset(int ordinal) {
        return perGroup == 1
                ? baseOffset + ordinal * groupBytes
                : baseOffset + ordinal / perGroup * groupBytes + ordinal % perGroup * recordBytes;
    }

    public long baseOffset() { return baseOffset; }
    public int perGroup() { return perGroup; }
    public long groupBytes() { return groupBytes; }
    public long recordBytes() { return recordBytes; }
    public int dimension() { return dimension; }
    public boolean bigEndian() { return bigEndian; }

    @Override
    public String toString() {
        return String.format("VectorBlockLayout[base %d, %d per %d-byte group, %d-byte records, dimension %d, %s]",
                baseOffset, perGroup, groupBytes, recordBytes, dimension, bigEndian ? "big-endian" : "native order");
    }
}
