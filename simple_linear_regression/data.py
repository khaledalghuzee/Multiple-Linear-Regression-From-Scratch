import pandas as pd

data = pd.read_csv(r'D:\drone\learning\ML\Advertisments_omdel\Advertising.csv')

x1 = data.TV.to_list()
x2 = data.Radio.to_list()
x3 = data.Newspaper.to_list()
y = data.Sales.to_list()