import matplotlib.pyplot as plt
import numpy as np

# Data hasil perhitungan (dalam bahasa Inggris)
# Peak (data sebelumnya 07.30-08.30)
peak = {
    'YOLOv8': {'Motorcycle': {'RMSE':60.72, 'MAE':51.29, 'MAPE':14.32, 'Acc':86.37},
               'Car':       {'RMSE':12.35, 'MAE':9.21,  'MAPE':11.84, 'Acc':88.71},
               'Bus':       {'RMSE':1.94,  'MAE':1.25,  'MAPE':61.67, 'Acc':9.09},
               'Truck':     {'RMSE':10.77, 'MAE':9.25,  'MAPE':387.42,'Acc':-246.88}},
    'YOLO26': {'Motorcycle': {'RMSE':70.10, 'MAE':56.75, 'MAPE':14.73, 'Acc':84.92},
               'Car':       {'RMSE':12.68, 'MAE':9.17,  'MAPE':11.11, 'Acc':88.76},
               'Bus':       {'RMSE':1.95,  'MAE':1.38,  'MAPE':98.33, 'Acc':0.00},
               'Truck':     {'RMSE':8.32,  'MAE':6.79,  'MAPE':342.06,'Acc':-154.69}}
}
# Offpeak (data 13.00-14.00)
offpeak = {
    'YOLOv8': {'Motorcycle': {'RMSE':46.09, 'MAE':37.25, 'MAPE':14.59, 'Acc':85.98},
               'Car':       {'RMSE':29.52, 'MAE':22.38, 'MAPE':14.57, 'Acc':84.35},
               'Bus':       {'RMSE':2.59,  'MAE':2.04,  'MAPE':147.78,'Acc':-96.00},
               'Truck':     {'RMSE':31.48, 'MAE':29.08, 'MAPE':162.91,'Acc':-32.70}},
    'YOLO26': {'Motorcycle': {'RMSE':44.32, 'MAE':36.67, 'MAPE':13.65, 'Acc':86.20},
               'Car':       {'RMSE':29.08, 'MAE':22.08, 'MAPE':14.51, 'Acc':84.56},
               'Bus':       {'RMSE':1.00,  'MAE':0.75,  'MAPE':64.44, 'Acc':28.0},
               'Truck':     {'RMSE':18.86, 'MAE':16.88, 'MAPE':99.71, 'Acc':23.0}}
}

vehicles = ['Motorcycle', 'Car', 'Bus', 'Truck']
metrics = ['RMSE', 'MAE', 'MAPE', 'Acc']
periods = ['Peak', 'Offpeak']
models = ['YOLOv8', 'YOLO26']
colors = {'YOLOv8': '#1f77b4', 'YOLO26': '#ff7f0e'}

# Buat figure dengan ukuran lebih lebar dan tinggi, serta atur spacing
fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(22, 10))


for i, period in enumerate(periods):
    data = peak if period == 'Peak' else offpeak
    for j, metric in enumerate(metrics):
        ax = axes[i, j]
        x = np.arange(len(vehicles))
        width = 0.35
        y1 = [data['YOLOv8'][v][metric] for v in vehicles]
        y2 = [data['YOLO26'][v][metric] for v in vehicles]
        
        bars1 = ax.bar(x - width/2, y1, width, label='YOLOv8', color=colors['YOLOv8'])
        bars2 = ax.bar(x + width/2, y2, width, label='YOLO26', color=colors['YOLO26'])
        
        ax.set_title(f'{period} - {metric}', fontsize=12, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(vehicles, rotation=45, ha='right', fontsize=9)
        ax.legend(fontsize=9)
        
        # Batasi y-axis untuk kasus ekstrem di Peak (MAPE dan Acc)
        if metric == 'MAPE' and period == 'Peak':
            ax.set_ylim(0, 450)
        elif metric == 'Acc' and period == 'Peak':
            ax.set_ylim(-300, 100)
        elif metric == 'MAPE' and period == 'Offpeak':
            ax.set_ylim(0, 200)
        elif metric == 'Acc' and period == 'Offpeak':
            ax.set_ylim(-120, 100)
        
        # Anotasi nilai di atas batang, dengan offset agar tidak bertabrakan
        for bar in bars1:
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            offset = 3 if height >= 0 else -10
            ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, offset), textcoords="offset points",
                        ha='center', va=va, fontsize=7, rotation=0)
        for bar in bars2:
            height = bar.get_height()
            va = 'bottom' if height >= 0 else 'top'
            offset = 3 if height >= 0 else -10
            ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, offset), textcoords="offset points",
                        ha='center', va=va, fontsize=7, rotation=0)
        
        # Tambahkan grid horizontal untuk memudahkan pembacaan
        ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.subplots_adjust(top=0.92)  # beri ruang untuk suptitle
plt.show()