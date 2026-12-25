cmake_minimum_required(VERSION 3.16)
project(TetrisNeuroEvo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(tetris_ai WIN32 src/main.cpp)
target_include_directories(tetris_ai PRIVATE src)
target_link_libraries(tetris_ai PRIVATE gdiplus gdi32 user32)

if(MINGW)
    target_compile_options(tetris_ai PRIVATE -O3 -Wall -Wextra)
    target_link_options(tetris_ai PRIVATE -static-libgcc -static-libstdc++)
endif()
