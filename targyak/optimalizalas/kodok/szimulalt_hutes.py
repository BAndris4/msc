import matplotlib.pyplot as plt
import numpy as np
import random
import math

num_of_cities = 30
T = 1
N = 50
TMIN = 0.001


locations = np.random.rand(2, num_of_cities)

D = np.zeros((num_of_cities, num_of_cities))

for i in range(num_of_cities):
    for j in range(i):
        D[i,j] = np.linalg.norm(locations[:, i] - locations[:, j])
        D[j,i] = D[i,j]
        
def cost(route, distances):
    c = distances[route[0], route[-1]]
    for k in range(num_of_cities - 1):
        c += distances[route[k], route[k+1]]        
    return c


route0 = list(range(num_of_cities))
c0 = cost(route0, D)
k = 0
sum_n = 0
bestroute = route0.copy()
bestcost = c0


plt.plot(locations[0, :], locations[1, :], 'r*-')
plt.plot([locations[0, -1], locations[0, 0]], [locations[1, -1], locations[1, 0]], 'b')
plt.show()

c_list = []

while T > TMIN:
    for n in range(N):
        ind = random.sample(range(num_of_cities), 2)
        route1 = route0.copy()
        route1[ind[0]] = route0[ind[1]]
        route1[ind[1]] = route0[ind[0]]
        c1 = cost(route1, D)
        if c1 < c0:
            route0 = route1
            c0 = c1
            c_list.append(c0)
            k += 1
            if c0 < bestcost:
                bestroute = route0.copy()
                bestcost = c0
        else:
            p = math.exp((c0 - c1) / T)
            r = random.random()
            if r < p:
                route0 = route1
                c0 = c1
                k += 1
        sum_n += 1
    T = 0.99 * T
    
print(f"{k / sum_n * 100}% elfogadás")

plt.plot(locations[0, bestroute], locations[1, bestroute], 'r*-')
plt.plot([locations[0, bestroute[-1]], locations[0, bestroute[0]]], [locations[1, bestroute[-1]], locations[1, bestroute[0]]], 'b')

plt.figure()
plt.plot(c_list)
plt.show()



