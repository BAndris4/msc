import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np


# a celfuggveny
def fv(x,y):
    #return    (x ** 4 / 4 + x ** 3 / 3 - x ** 2) + 1 + y ** 4 / 4 + y ** 3 / 3 - y ** 2 + 1
    # Rosenbrock
    return 100*(y-x**2)**2+(1-x)**2
##############################################################################################
# a celfuggveny gradiense
def fvgrad(x):
    #return np.array([[x[0,0] ** 3 + x[0,0] ** 2 - 2 * x[0,0]], [x[1,0] ** 3 + x[1,0] ** 2 - 2 *x[1,0]] ])
    # Rosenbrock
    return np.array([[-400*x[0,0]*(x[1,0]-x[0,0]**2)-2*(1-x[0,0])],
                      [200*(x[1,0]-x[0,0]**2)]])


##############################################################################################

# a celfuggveny Hesse-matrixa
def fvhesse(x):
    #return np.array([[3*x[0,0] ** 2 + 2*x[0,0]  - 2 , 0],[0, 3 * x[1,0] ** 2 + 2* x[1,0]  - 2]])
    # Rosenbrock
    return np.array([[ 1200*x[0,0]**2-400*x[1,0]+2 , -400*x[0,0] ],
                     [ -400*x[0,0] , 200  ]])

##############################################################################################

fv1 = lambda x: fv(x[0],x[1])

##############################################################################################
#############################################################################################
# visszaleptetes - egy lepeshosszvalaszto algoritmus
def backtrack(fun,x,g,p,alfa=0.5,c=1e-4,rho=0.5):
    while fun(x + alfa * p) > fun(x) + alfa * c* np.transpose(g(x)) @ p:
        alfa = rho * alfa
    return alfa
#############################################################################################
#############################################################################################


def newtonm(fun,gfv,hfv,x0,n,tol):
    # A következő két sor csak akkor kell, ha a fv hívásánál x0 
    # egy lista. Az első parancs numpy tömbbé alakítja, a második
    # hatására 2dim tömb lesz (oszlopvektor)
    x0 = np.array(x0)
    x0 = x0[:,np.newaxis]
    
    k = 0
    g = gfv(x0)  
    pontok = x0
    fval = [fun(x0)]
    while (np.linalg.norm(g) > tol) and k < n:
        x0 = x0 - np.linalg.inv(hfv(x0)) @ g
        g = gfv(x0)
        k+=1
        pontok = np.append(pontok,x0,axis=1)
        fval.append(fun(x0))
    return pontok, fval, k

##############################################################################################

def bfgsm(fun,gfv,x0,alfa0,n,tol):
    # a kezdővektorból oszlopvektort csinálok
    x0 = np.array(x0)
    x0 = x0[:,np.newaxis]
    k = 0
    g = gfv(x0)
    pontok = x0
    fval = [fun(x0)]
    
    # a Hesse első közelítése az egységmátrix 
    # (egy lépés gradiens módszerrel)
    H = np.identity(len(x0))
    
    # A H frissítéséhez kell majd az egységmátrix
    E = np.identity(len(x0))
    alfa=[]
    while (np.linalg.norm(g) > tol) and k < n:
        # most a Hesse inverze helyett a H-val számolunk
        p =  -H @ g
        # a lépéshossz visszaléptetéssel
        # elmentem a lépéshosszakat is
        a = backtrack(fun,x0,gfv,p,alfa0)
        alfa.append(a)
        
        # később kell majd az utolsó két közelítés különbsége
        # ezt már most így tárolom (s), nem akarom duplán 
        # számolni
        s = a * p
        # az új közelítőpont, illetve a gradiens ott
        x1 = x0 + s
        g1 = gfv(x1)
        k+=1
        pontok = np.append(pontok,x1,axis=1)
        fval.append(fun(x1))
        
        # a H frissítése
        y = g1 - g
        c = np.transpose(y)@ s
        H = (E - s @ np.transpose(y) / c) @ H @ (E - y @ np.transpose(s) / c) + s @ np.transpose(s) / c
        x0 = x1
        g = g1
    return pontok, fval, k, alfa
        
##############################################################################################
#p, f, m = newtonm(fv1,fvgrad,fvhesse,[-2.6,-2.2],400,1e-8)
#rosenbrock
p, f, m = newtonm(fv1,fvgrad,fvhesse,[-1.2,1],400,1e-8)

print('Newton')
print('lépések száma:',m)

for i in range(m):
    print(f'k={i}, x={p[:,i]}, f(x)={f[i]}')


##############################################################################################
p2, f2, m2, alfa = bfgsm(fv1,fvgrad,[-1.2,1],0.5,400,1e-8)

print('BFGS')
for i in range(m2):
    print(f'k={i}, x={p2[:,i]}, f(x)={f2[i]}, alfa={alfa[i]}')

# a celfüggveny szintvonalai
#xx = np.linspace(-3,3,100)
#yy = xx.copy()

# rosenbrock
xx = np.linspace(-1.5,2,100)
yy = np.linspace(-3.5,4,100)
xmatrix, ymatrix = np.meshgrid(xx, yy)
zmatrix= fv(xmatrix,ymatrix)

#plt.contour(xmatrix,ymatrix,zmatrix,levels=np.linspace(-3,3,15))
#rosenbrock
plt.contour(xmatrix,ymatrix,zmatrix,levels=np.linspace(0,1500,25))
#plt.axis("equal")
plt.plot(p[0,:],p[1,:],c='r')
plt.plot(p2[0,:],p2[1,:],c='b')
plt.show()

##############################################################################################


plt.plot(np.linspace(0,m,m+1),f,c='r')
plt.xlabel('lepesek szama')
plt.ylabel('fuggvenyertek')
plt.title('Newton')
plt.show()

plt.plot(np.linspace(0,m2,m2+1),f2,c='r')
plt.xlabel('lepesek szama')
plt.ylabel('fuggvenyertek')
plt.title('BFGS')
plt.show()
