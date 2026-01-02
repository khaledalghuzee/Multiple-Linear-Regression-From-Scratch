import numpy as np

class MultipleLinearRegression:
    def __init__(self, learning_rate, iteration):
        self.alpha = learning_rate
        self.iteration = iteration
        self.weights = None
        self.bias = 0
        self.cost = None

    def linear_regresstion(self, X, target):
        '''
        القيام بعمل تدريب باستخدام الانحدار الخطي
        
        :param X: features ويفضل أن تكون مطبعة 
        :param target: target
        '''
        samples_num, featuers_num = X.shape
        self.weights = np.zeros(featuers_num)

        for i in range(self.iteration):
            # حساب نسبة الخطأ
            error = np.dot(X, self.weights) + self.bias - target
            
            # حساب المشتقات (Gradients)
            dw = (1/samples_num) * np.dot(X.T, error)
            db = (1/samples_num) * np.sum(error)
            
            # تحديث المعلمات
            self.weights -= self.alpha * dw
            self.bias -= self.alpha * db
            
            if i % 1000 == 0:
                cost = (1/(2*samples_num)) * np.sum(error**2)
                self.cost = cost
                print(f"Iteration {i}: Cost {self.cost}", end='\r')

