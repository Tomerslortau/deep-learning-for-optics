import matplotlib.pyplot as plt
import os

def imc(spots):
    plt.figure()
    for s in spots:
        plt.scatter(s[:,0], s[:,1])
    
    plt.savefig("/tmp/j.png")
    os.system("code /tmp/j.png")
