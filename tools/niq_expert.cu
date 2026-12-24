// Qwen4 INT6 group-64 slab. One warp per output row, no unpacked weight buffer.
// A block contains eight warps. Each lane reads 4 weights from 3 bytes.
extern "C" __global__ void int6_gemv(
    const unsigned char *slab, const float *input, float *output,
    int offset, int rows, int columns) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const unsigned char *matrix = slab + offset;
    const unsigned short *scales =
        reinterpret_cast<const unsigned short *>(matrix + rows * columns / 4 * 3);
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int col = lane * 4; col < columns; col += 128) {
        const int index = row * columns + col;
        const unsigned char *ptr = matrix + (index / 4) * 3;
        unsigned int word = ptr[0] | (ptr[1] << 8) | (ptr[2] << 16);
        float local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = int(word & 63) - 32;
            local += input[col + i] * float(q);
            word >>= 6;
        }
        const float scale = __uint_as_float(unsigned(scales[index / 64]) << 16);
        sum += local * scale;
    }
    #pragma unroll
    for (int stride = 16; stride > 0; stride /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, stride);
    }
    if (lane == 0) output[row] = sum;
}

extern "C" __global__ void swiglu(const float *gate_up, float *hidden) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float gate = gate_up[i];
    hidden[i] = gate * gate_up[i + 512] / (1.0f + expf(-gate));
}
