#pragma once
#include "etna/GpuSharedResource.hpp"
#include <vector>


template <typename T1, typename T2, std::invocable<T1&, T2&> F>
void iterate_together(etna::GpuSharedResource<T1>& res1, etna::GpuSharedResource<T2>& res2, const F& function) {
    std::vector<T1*> res1ElemsPointers;
    res1.iterate([&res1ElemsPointers](T1& elem){
        res1ElemsPointers.push_back(&elem);
    });

    std::size_t i = 0;
    res2.iterate([&i, &function, &res1ElemsPointers](T2& elem){
        std::invoke(function, *(res1ElemsPointers[i]), elem);
        ++i;
    });
}
