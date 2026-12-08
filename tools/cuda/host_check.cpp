// Exercise the same indexing and arithmetic on host threads simulated serially.
#include <array>
#include <cassert>
#define __global__
struct Dim { unsigned x; };
static Dim blockIdx, blockDim, threadIdx;
#include "strict_f64.cu"
int main() {
    double a[]{1,2,3,4}, b[]{5,6,7,8};
    std::array<double,5> out{0,0,0,0,99};
    blockDim.x = 3;
    for (unsigned block = 0; block < 2; ++block)
        for (unsigned lane = 0; lane < 3; ++lane) {
            blockIdx.x = block;
            threadIdx.x = lane;
            mn19_matmul(2,2,2,a,b,out.data());
        }
    assert((out == std::array<double,5>{19,22,43,50,99}));
    const double expected[]{6,-4,5,0.2};
    for (unsigned op = 1; op <= 4; ++op) {
        blockIdx.x = threadIdx.x = 0;
        mn19_element(op,1,a,b,out.data());
        assert(out[0] == expected[op-1]);
    }
    mn19_sum(4,a,out.data());
    assert(out[0] == 10);
}
