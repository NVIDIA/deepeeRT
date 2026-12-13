# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Minimal downstream project used by CI: consumes an *installed*
# deepeeRT through find_package(), from both C and C++, to check that
# the install tree, the exported target and the public header work.

cmake_minimum_required(VERSION 3.24)
project(dprt_install_test LANGUAGES C CXX)

find_package(dprt REQUIRED)

add_executable(dprt_consumer_c main.c)
target_link_libraries(dprt_consumer_c PRIVATE dprt::dprt)

add_executable(dprt_consumer_cpp main.cpp)
target_link_libraries(dprt_consumer_cpp PRIVATE dprt::dprt)
