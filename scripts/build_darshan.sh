#!/bin/bash
# Darshan 3.5.0 into $HOME/opt, from the release tarball unpacked in ~/src.
# The non-MPI runtime is the one the Python harness preloads.
set -eux
source /etc/profile.d/modules.sh
module load comp/gcc/12.3.0 lib/openmpi/4.1.6
SRC=$HOME/src/darshan-3.5.0
P=$HOME/opt/darshan-3.5.0
B=$HOME/src/build
mkdir -p $B/util $B/rt-nompi $B/rt-mpi
cd $B/util && $SRC/configure --prefix=$P --enable-darshan-util --disable-darshan-runtime CC=gcc && make -j8 && make install || exit 1
cd $B/rt-nompi && $SRC/configure --prefix=$P-nompi --enable-darshan-runtime --disable-darshan-util --without-mpi \
   --with-log-path-by-env=DARSHAN_LOGDIR --with-jobid-env=SLURM_JOB_ID CC=gcc && make -j8 && make install || exit 1
cd $B/rt-mpi && $SRC/configure --prefix=$P-mpi --enable-darshan-runtime --disable-darshan-util \
   --with-log-path-by-env=DARSHAN_LOGDIR --with-jobid-env=SLURM_JOB_ID CC=mpicc && make -j8 && make install || exit 1
echo BUILD_DONE
