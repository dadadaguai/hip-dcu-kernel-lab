# Lesson XXX - 踩坑笔记 / 学习心得

## 问题一：
[liangjd@login03 lesson008_scale]$ hipcc -o2 *.cpp *.hip -o test
/tmp/main-1ea494.o：在函数‘main’中：
main.cpp:(.text+0xe1)：对‘scale_cpu(float const*, float*, int, float)’未定义的引用
main.cpp:(.text+0x14a)：对‘scale_gpu(float const*, float*, int, float)’未定义的引用
clang-14: error: linker command failed with exit code 1 (use -v to see invocation)

已解决：因为main函数里面的定义和cpu，dcu的函数定义不匹配