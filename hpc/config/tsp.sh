# Paramètres du benchmark
# Une seule taille : SIZES=16
# Plusieurs tailles : liste  -> SIZES="8 12 16"
#                     range  -> SIZES=$(seq 8 4 20)   # 8 12 16 20
SIZES="22 24 26 28 30 32 34 36 38 40 42 46 48 50 100" 
INSTANCES=30
RUNS=1
ITERS=10000
SHOTS=200
ROUNDS=100
TOL=0.01
PATIENCE=50

# Paramètres SLURM
JOB_NAME=tsp_ifvqe_bench
TIME=168:00:00
CPUS_PER_TASK=1
MEM=16G
N_SHARDS=$INSTANCES
PARTITION=cpu-dedicated
ACCOUNT=dedicated-cpu@lirmm
MAIL_USER=imran.meghazi@lirmm.fr
MAIL_TYPE=END