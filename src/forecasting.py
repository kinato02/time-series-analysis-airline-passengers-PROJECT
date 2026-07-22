import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

df=pd.read_csv('data/airline-passengers.csv',parse_dates=['Month'],index_col='Month')
decomp=seasonal_decompose(df['Passengers'],model='additive',period=12)
fig=decomp.plot()
fig.savefig('reports/plots/decomposition.png')
df['MA_6']=df['Passengers'].rolling(6).mean()
df['MA_12']=df['Passengers'].rolling(12).mean()
plt.figure(figsize=(10,5))
plt.plot(df['Passengers'],label='Passengers')
plt.plot(df['MA_6'],label='MA6')
plt.plot(df['MA_12'],label='MA12')
plt.legend()
plt.savefig('reports/plots/moving_average.png')
with open('reports/report.txt','w') as f:
    f.write('Time Series Analysis completed.')
print('Done')
