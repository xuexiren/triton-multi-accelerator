// Test-only interposer. Inject a return code on MLU 0 after real work completes.
#include <cnrt.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdlib>

extern "C" cnrtRet_t
cnrtQueueSync(cnrtQueue_t queue)
{
  // The Triton backend loads CNRT with local symbol visibility.
  static auto sync = reinterpret_cast<decltype(&cnrtQueueSync)>(
      dlsym(dlopen("libcnrt.so", RTLD_NOW), "cnrtQueueSync"));
  const auto rc = sync(queue);
  const char* marker = std::getenv("CAMBRICON_TEST_FAULT_FILE");
  int device;
  if (rc == cnrtSuccess && marker != nullptr && access(marker, F_OK) == 0 &&
      cnrtGetDevice(&device) == cnrtSuccess && device == 0) {
    return cnrtErrorNotReady;
  }
  return rc;
}
