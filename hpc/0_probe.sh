#!/bin/bash
# Run on the UHEM login node:  bash hpc/0_probe.sh > probe.txt 2>&1   and send probe.txt to Claude.
# Only reads: reports the scheduler, partitions, node sizes, compilers, Python, modules, disk and internet.
echo "== host / OS";   hostname; cat /etc/os-release 2>/dev/null | head -3; uname -m
echo "== user / dirs"; whoami; echo "HOME=$HOME"; ls -d /scratch* /work* /lustre* 2>/dev/null; df -h $HOME 2>/dev/null | tail -1
echo "== quota";       (quota -s 2>/dev/null || lfs quota -h -u $USER /scratch 2>/dev/null) | head -10
echo "== slurm";       sinfo --version 2>/dev/null; sinfo -o "%P %a %l %D %c %m %G" 2>/dev/null
echo "== my accounts"; sacctmgr -n show assoc user=$USER format=account,partition,qos 2>/dev/null | head -20
echo "== compilers";   which g++ gcc clang++ 2>/dev/null; g++ --version 2>/dev/null | head -1
echo "== python";      for p in python3 python3.12 python3.13 conda mamba micromamba; do printf "%-12s " $p; command -v $p || echo -; done; python3 --version 2>/dev/null
echo "== modules (python/gcc/conda/anaconda/miniforge)"; module avail 2>&1 | tr ' ' '\n' | grep -i -E "python|gcc|conda|anaconda|miniforge|mamba" | sort -u | head -40
echo "== internet";    for u in https://huggingface.co https://pypi.org https://github.com; do printf "%-26s " $u; curl -s -o /dev/null -m 10 -w "%{http_code}\n" $u || echo FAIL; done
echo "== cores here";  nproc; free -g | head -2
