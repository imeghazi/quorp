# Paramètres du benchmark
# Une seule taille : SIZES=16
# Plusieurs tailles : liste  -> SIZES="8 12 16"
#                     range  -> SIZES=$(seq 8 4 20)   # 8 12 16 20
SIZES="16"
INSTANCES=30
RUNS=1
ITERS=1000
SHOTS=100
ROUNDS=10
TOL=1
PATIENCE=25

# Paramètres SLURM
JOB_NAME=tsp_ifvqe_bench
TIME=12:00:00
CPUS_PER_TASK=8
MEM=16G
N_SHARDS=10
PARTITION=cpu-dedicated
ACCOUNT=dedicated-cpu@lirmm
MAIL_USER=imran.meghazi@lirmm.fr
MAIL_TYPE=END