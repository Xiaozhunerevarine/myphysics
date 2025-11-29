import numpy as np
import matplotlib.pyplot as plt
import csv
import pandas as pd
from numba import njit
from numba.typed import List
import multiprocessing as mp #TODO: TAKE THIS OUT WHEN WE WANT TO UPLOAD TO THE UNI CLUSTER

@njit
def initialize_spins(N):
    spins=np.random.randint(0,2,size=(N,N,N))
    return spins*2-1

@njit
def wolff_step(spins, beta):
    N=spins.shape[0]
    x=np.random.randint(0,N)
    y=np.random.randint(0,N)
    z=np.random.randint(0,N)
    cluster_spin=spins[x,y,z]
    mask=np.zeros(spins.shape,dtype=np.bool_)
    mask[x,y,z] = True
    queue=List()
    queue.append((x,y,z))
    offsets=np.array([[ 1,0,0],[-1,0,0],
                        [0,1,0],[0,-1,0],
                        [0,0,1],[0,0,-1]], dtype=np.int64)
    p_add=1-np.exp(-2*beta)
    while len(queue)>0:
        cx,cy,cz=queue.pop()
        for k in range(6):
            dx=offsets[k,0]
            dy=offsets[k,1]
            dz=offsets[k,2]
            nx=(cx+dx)%N
            ny=(cy+dy)%N
            nz=(cz+dz)%N
            if (not mask[nx,ny,nz]) and (spins[nx,ny,nz]==cluster_spin):
                if np.random.rand()<p_add:
                    mask[nx,ny,nz]=True
                    queue.append((nx,ny,nz))
    #Flip cluster, yet to implement the more efficient magnetization calculation
    for i in range(N):
        for j in range(N):
            for k in range(N):
                if mask[i, j, k]:
                    spins[i, j, k] = -spins[i, j, k]
    return spins

@njit
def measure_magnetization(spins):
    return np.mean(spins)

def susceptibility(m_values,beta,N):
    m2_mean = np.mean(m_values**2)
    return beta*(N**3)*m2_mean

@njit
def measure(N,beta,nummeasurements,autocorr,equilibriationsteps):
    spins=initialize_spins(N)
    for _ in range(equilibriationsteps):
        spins=wolff_step(spins,beta)
    measurements=np.zeros(nummeasurements)
    measurements[0]=measure_magnetization(spins)
    for i in range(1,nummeasurements):
        for _ in range(autocorr):
            spins=wolff_step(spins,beta)
        measurements[i]=measure_magnetization(spins)
    return measurements

def jackknife(data, func): #Not necessarily numba-ed because it's not that heavy
    data=np.asarray(data)
    n=len(data)
    full_est=func(data)
    jk_estimates=np.empty(n,dtype=np.float64)
    for i in range(n):
        jk_estimates[i]=func(np.concatenate((data[:i],data[i+1:])))
    jk_mean=np.mean(jk_estimates)
    variance=(n-1)*np.mean((jk_estimates-jk_mean)**2)
    error=np.sqrt(variance)
    return full_est,error

def multithreading_measure(args):
    N,beta,nummeasurements,autocorr,equilibriationsteps=args
    print(f'Starting N={N}, beta={beta:.5f}')
    measurements=measure(N,beta,nummeasurements,autocorr,equilibriationsteps)
    sus, err = jackknife(measurements, lambda m: susceptibility(m, beta, N))
    with open("results.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([beta,N,sus,err])
    print(f'Finished N={N}, beta={beta:.5f}')
    

if __name__ == "__main__":
    Nlist = [26,28,30]
    betalist = np.linspace(0.235,0.28,10)
    nummeasurements = 10000
    autocorr = 7
    equilibriationsteps = 1000

    # Prepare arguments for multiprocessing
    args_list = []
    for N in Nlist:
        for beta in betalist:
            args_list.append((N, beta, nummeasurements, autocorr, equilibriationsteps))

    # Use multiprocessing to run measurements in parallel
    with mp.Pool(processes=mp.cpu_count()-1) as pool:
        pool.map(multithreading_measure, args_list)