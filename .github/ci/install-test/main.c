/* SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0 */

/* Compiled as both C (main.c) and C++ (main.cpp includes this
   file). CI runners have no GPU, so this does not create a context;
   it only checks that the public API compiles and links. */

#include <dprt/dprt.h>
#include <stdio.h>

int main(void)
{
  /* take the address of every API function so the linker has to
     resolve all of them from the installed library */
  const void *api[] = {
    (const void *)&dprtContextCreate,
    (const void *)&dprtCreateTriangles,
    (const void *)&dprtCreateTrianglesGroup,
    (const void *)&dprtCreateModel,
    (const void *)&dprtTrace,
    (const void *)&dprtFreeModel,
    (const void *)&dprtFreeTriangles,
    (const void *)&dprtFreeGroup,
    (const void *)&dprtFreeContext,
  };
  int i;
  for (i = 0; i < (int)(sizeof(api)/sizeof(api[0])); i++)
    if (!api[i]) {
      printf("dprt API function #%d did not resolve\n", i);
      return 1;
    }
  printf("dprt %d.%d.%d: all API functions resolved\n",
         DPRT_VERSION_MAJOR, DPRT_VERSION_MINOR, DPRT_VERSION_PATCH);
  return 0;
}
