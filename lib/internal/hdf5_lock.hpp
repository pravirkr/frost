#pragma once

// One lock for every libhdf5 call in the process. libhdf5 is often built
// without thread safety (Ubuntu's libhdf5-dev is), and then calls from two
// threads corrupt its global state even on different files. psrio's HDF5
// filterbank reader and the cutout writer both take this lock.
//
// Never wait for another thread while holding it.

#include <mutex>

namespace frost::internal {

std::recursive_mutex& hdf5_mutex() noexcept;

} // namespace frost::internal
