#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "experiments/megamoe/csrc/w8a8_tuning_gate.hpp"

int main()
{
    using namespace deepep::megamoe;
    assert(W8A8BackwardKernelTransport(32,20)==22);
    assert((W8A8BackwardKernelTransport(32,20)&28)==(20&28));
    assert(W8A8BackwardKernelTransport(16,20)==20);
    assert(W8A8BackwardKernelTransport(32,16)==16);
    assert(W8A8BackwardKernelTransport(32,22)==22);
    assert(!UseW8A8TrainingTuning(32,4096,7168,2560,8,8,20,10,true,true,true,false,false));
    assert(UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,true,true,true,false,false));
    assert(UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,22,10,true,true,true,false,false));
    for (uint32_t mask : {0U,16U,17U,18U,19U,21U,23U,31U})
        assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,mask,10,true,true,true,false,false));
    for (uint32_t world : {8U,16U,64U})
        assert(!UseW8A8BackwardTrainingTuning(world,4096,7168,2560,8,8,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4095,7168,2560,8,8,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7167,2560,8,8,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2304,8,8,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,7,8,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,7,20,10,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,11,true,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,false,true,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,true,false,true,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,true,true,false,false,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,true,true,true,true,false));
    assert(!UseW8A8BackwardTrainingTuning(32,4096,7168,2560,8,8,20,10,true,true,true,false,true));
}
