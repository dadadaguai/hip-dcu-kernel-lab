#!/bin/bash
#SBATCH -J dcu_test                 #作业名称
#SBATCH -N 1                     #节点数
#SBATCH -n 4                  #申请核心数
#SBATCH --gres=dcu:1             #每个节点申请dcu数量
#SBATCH -p  kshdnormal           #队列名称 使用whichpartition 查看
#SBATCH -o %j.out
#SBATCH -e %j.err

hipprof --hip-trace ./lessons/lesson009_axpy/test
# time ./lessons/lesson009_axpy/test
