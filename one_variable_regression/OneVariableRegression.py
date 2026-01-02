import matplotlib.pyplot as plt
import numpy as np

x_axis = np.array([1,2,3,4,5,6,7,8,9,10,11,12])
y_axis = np.array([300,500,700,900,1100,1300,1500,1700,1900,2100,2300,2500])



def price_computing(x,w,b):
    m = x.shape[0]
    f_x_ = np.zeros(m)
    for i in range((m)):
        f_x_[i] = x[i] * w + b
    return f_x_

f_x_ = price_computing(x_axis,200,100)

plt.scatter(x_axis,y_axis,marker='+',c="r",label= 'real y')
plt.plot(x_axis,f_x_,c= 'b',label= 'our prediction')      
plt.ylabel("price in 1000s dolars")
plt.xlabel('size in 100 feet')
plt.title("Housing Prices")
plt.legend()
plt.show()