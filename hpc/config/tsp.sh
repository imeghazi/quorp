# Paramètres du benchmark
# Une seule taille : SIZES=16
# Plusieurs tailles : liste  -> SIZES="8 12 16"
#                     range  -> SIZES=$(seq 8 4 20)   # 8 12 16 20
SIZES="4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 46 48 50 100" 
INSTANCES=30
RUNS=1
ITERS=1000
SHOTS=200
ROUNDS=20
TOL=0.01
PATIENCE=50

declare -A ITERS_BY_SIZE=(
    [24]=1500
    [26]=1500
    [28]=1500
    [30]=1500
    [32]=2000
    [34]=2000
    [36]=2000
    [38]=2000
    [40]=2000
    [42]=2500
    [44]=2500
    [46]=2500
    [48]=2500
    [50]=2500
    [100]=3000
)
declare -A INSTANCES_BY_SIZE=(
)

# Paramètres SLURM
JOB_NAME=tsp_ifvqe_bench
TIME=24:00:00
CPUS_PER_TASK=8
MEM=16G
N_SHARDS=$INSTANCES
PARTITION=cpu-dedicated
ACCOUNT=dedicated-cpu@lirmm
MAIL_USER=imran.meghazi@lirmm.fr
MAIL_TYPE=END