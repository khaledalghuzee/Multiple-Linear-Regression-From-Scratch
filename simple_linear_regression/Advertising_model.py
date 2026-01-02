import numpy as np
from data import x1,x2,x3 , y
from time import perf_counter
# from os import system

# بيانات وهمية
featuer1 = np.array(x1)  # ميزات
featuer2 = np.array(x2)  # ميزات
featuer3 = np.array(x3)  # ميزات

target = np.array(y)  # أهداف
 # هدف وهمي
 
# قيم أولية للمعاملات
w1 =45    #0.055937228; 
w2 = 45   #0.1132663385957301
w3 = 45   #0.0036529289730527054
c =  7   #4.078983054238176 # قيمة الانحياز;


def cost_function(featuer1,featuer2,featuer3, target, w1, w2, w3, c):
    list_num = featuer1.shape[0]
    sum_fun = np.sum(np.array(((np.dot(np.array([featuer1, featuer2, featuer3]).T, np.array([w1, w2, w3])) + c) - target)**2))  # حساب الفرق بين التوقعات والأهداف
    # حساب التكلفة
    cost = (1/(2*list_num)) * (sum_fun)
    return cost



def gradient_descent(featuer1, featuer2, featuer3, target, w1, w2, w3, c, alpha=0.0001):
    list_num = featuer1.shape[0]  # عدد العناصر في البيانات

    x = np.array([featuer1, featuer2, featuer3]).T  # تحويل الميزات إلى مصفوفة
    w = np.array([w1, w2, w3])  # تحويل المعلمات
    error = ((np.dot(x, w) + c) - target)  # حساب الفرق بين التوقعات والأهداف
    w1_sum = sum(error * featuer1)   
    w2_sum = sum(error * featuer2)
    w3_sum = sum(error * featuer3)
    c_sum = np.sum(error)
    temp_W1 = w1 - (alpha * (1/list_num) * w1_sum)
    temp_W2 = w2 - (alpha * (1/list_num) * w2_sum)
    temp_W3 = w3 - (alpha * (1/list_num) * w3_sum)     
    temp_C = c - (alpha * (1/list_num) * c_sum)
    return temp_W1,temp_W2,temp_W3, temp_C

# تنفيذ الانحدار التدرجي
start = perf_counter()  # بدء قياس الوقت
print("Training started...")
iteration = 0
rate = 0
while True:
    iteration += 1
    # if  iteration % 2000 == 0:print('▒',end='') # طباعة نقطة لتوضيح تقدم التدريب
    # if iteration % 2000 == 0:
    #     rate += 1
    #     system('cls')
    #     print(f" {rate}% ", end='')
    cost = cost_function(featuer1, featuer2, featuer3, target, w1, w2, w3, c)
    print("Cost:", cost)  # طباعة تكلفة النموذج
    print("New w1:", w1,"New w2:", w2,"New w3:", w3, "New c:", c)  # طباعة القيم الجديدة للمعاملات
    # تحديث المعاملات باستخدام الانحدار التدرجي
    w1, w2, w3, c  =  gradient_descent(featuer1, featuer2, featuer3, target, w1, w2, w3, c, alpha=0.000065)
    cost2 = cost_function(featuer1, featuer2, featuer3, target, w1, w2, w3, c)
    goal = cost - cost2
    
    if cost <=1 or iteration >= 200000 :  # شرط للتوقف
        print("\nTraining completed after", iteration, "iterations.")
        print("Final weights:", w1, w2, w3, "Final bias:", c)
        print
        break

print("Training time:", perf_counter() - start)  # طباعة الوقت المستغرق للتدريب
print("Final cost:", cost2)  # طباعة التكلفة النهائية
