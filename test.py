import pandas as pd

# 设置 CSV 文件路径
csv_file = r'C:\Users\25224\Desktop\FYP\SIMP\topopt_results_3000iter.csv'  # 请确保路径正确

# 读取 CSV 文件
df = pd.read_csv(csv_file)

# 提取图像文件中的迭代编号
image_filename = '31.png'  # 假设这是您要读取的图像文件
iteration_number = int(image_filename.split('.')[0])  # 从文件名 '31.png' 提取迭代号 31

# 获取与迭代号对应的数据
def get_data_for_iteration(iteration_number, dataframe):
    # 查找与指定迭代号匹配的行
    row = dataframe[dataframe['iteration'] == iteration_number]
    if not row.empty:
        return row.iloc[0]  # 返回找到的第一行
    else:
        return None  # 如果没有找到对应的迭代号数据

# 获取图像对应的迭代数据
data = get_data_for_iteration(iteration_number, df)

# 如果找到数据，显示相关字段
if data is not None:
    print(f"Iteration {iteration_number} data:")
    print(data[['volfrac', 'load_x', 'load_y', 'support_x', 'support_y', 'random_force']])
else:
    print(f"没有找到迭代号为 {iteration_number} 的数据")

