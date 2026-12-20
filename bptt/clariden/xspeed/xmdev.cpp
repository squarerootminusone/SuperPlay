// XLA's device description as a launch setting: a preloaded library that answers XLA's cuDeviceGetAttribute queries
// with other values (XS_CUATTR_<attribute>=<value>, on while XS_CUATTR_ON is set), so that XLA's fusion cost model sees
// another GPU. From XSoma's native/xmdev.cpp (github.com/nico-bohlinger/xsoma, MIT, Nico Bohlinger), itself from
// XMimic's; here with one log line per changed attribute. XLA reaches the driver through dlsym (TSL's CUDA stubs),
// which this library intercepts. Attributes: 36 memory clock (kHz), 37 memory bus width (bits), 13 SM clock (kHz),
// 38 L2 bytes. XMimic's "bw" (an L40S's memory bandwidth): 36=9001000, 37=384.
// Rule: one persistent JAX cache folder per description (JAX's cache key does not know it).
//   g++ -O2 -shared -fPIC -o libxmdev.so xmdev.cpp -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern "C" {
typedef int (*attr_fn)(int*, int, int);
typedef void* (*dlsym_fn)(void*, const char*);
static attr_fn real_attr = nullptr;
static dlsym_fn real_dlsym = nullptr;
static unsigned long long logged = 0;  // attributes already reported (bit a for attribute a < 64)
static void find_dlsym() {
  if (real_dlsym) return;
  const char* vers[] = {"GLIBC_2.34", "GLIBC_2.17", "GLIBC_2.2.5"};
  for (int i = 0; i < 3 && !real_dlsym; i++) real_dlsym = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", vers[i]);
}
int xs_cuDeviceGetAttribute(int* pi, int attrib, int dev) {
  if (!real_attr) return 999;
  int rc = real_attr(pi, attrib, dev);
  char name[64];
  snprintf(name, sizeof name, "XS_CUATTR_%d", attrib);
  const char* v = getenv(name);
  if (v && rc == 0) {
    int was = *pi;
    *pi = atoi(v);
    if (attrib >= 0 && attrib < 64 && !(logged >> attrib & 1ull)) {
      logged |= 1ull << attrib;
      fprintf(stderr, "xmdev: device %d attribute %d: %d -> %d\n", dev, attrib, was, *pi);
    }
  }
  return rc;
}
void* dlsym(void* handle, const char* name) {
  find_dlsym();
  if (!real_dlsym) return nullptr;
  void* p = real_dlsym(handle, name);
  if (p && name && strcmp(name, "cuDeviceGetAttribute") == 0 && getenv("XS_CUATTR_ON")) {
    real_attr = (attr_fn)p;
    return (void*)&xs_cuDeviceGetAttribute;
  }
  return p;
}
}
