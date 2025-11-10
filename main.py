import os
import shutil
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt, rcParams
from sklearn import linear_model
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense

output_dir = os.path.join('output/')

try:
    if os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
except OSError as e:
    print(f"Error: {e.strerror}")

names = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI',
    'PedigreeFunction', 'Age', 'Outcome'
]

data = pd.read_csv("data.csv", names=names)

sns.set_context("paper", rc={ "axes.labelsize": 18 })
plot = sns.pairplot(data, hue='Outcome', palette='Set2', corner=True, height=1.5)

for ax in plot.axes.flatten():
    if ax:
        ax.set_xlabel(ax.get_xlabel(), rotation=-55, horizontalalignment='left')
        ax.set_ylabel(ax.get_ylabel(), rotation=-55, horizontalalignment='right')

corr = data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr[(corr >= 0.2) | (corr <= -0.2)], cmap='viridis', vmax=1.0, vmin=-1.0, linewidths=0.1, annot=True, annot_kws={"size": 8}, square=True)
plt.savefig(output_dir + 'Correlation Matrix')

data_copy = data.copy()

for c in ['BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'Glucose']:
  data_copy[c].replace(to_replace = 0, value = np.nan, inplace=True)
  
data_copy.isnull().sum()

for c in ['BloodPressure', 'BMI', 'SkinThickness', 'Insulin']:
    data[c].replace(to_replace = 0, value = data[c].median(), inplace=True)

for metric in ["Glucose"]:
    X = data[data[metric] != 0]
    X = X.drop(columns = [metric])
    y = data.loc[data[metric] != 0, metric]
    print("Training: ", metric, X.shape, y.shape)
    model = linear_model.LinearRegression()
    model.fit(X, y)
    X_miss = data[data[metric] == 0]
    X_miss = X_miss.drop(columns = [metric])
    print("missing values:", X_miss.shape)
    data.loc[data[metric] == 0, metric] = model.predict(X_miss)

for feature in ['SkinThickness', 'Insulin', 'BMI', 'PedigreeFunction', 'Age']:
    data[feature] = np.log(data[feature])

feature_names = list(data.columns)[:8]
rcParams['figure.figsize'] = 20,15
sns.set(font_scale = 1)
sns.set_style("white")
sns.set_palette("bright")
plt.subplots_adjust(hspace=0.5)
i = 1;

plt.clf()

for name in feature_names:
    plt.subplot(4,2,i)
    sns.histplot(data=data, x=name, hue="Outcome",kde=True,palette="BuGn")
    i = i + 1

plt.savefig(output_dir + 'Distribution Plots')

scaler = StandardScaler()
train_data = data.to_numpy()
train_data[:, :8] = scaler.fit_transform(train_data[:, :8])

X = train_data[:, [0, 1, 5, 7]]
Y = pd.get_dummies(train_data[:, 8])
X_train, X_assess, Y_train, Y_assess = train_test_split(X, Y, test_size=0.4, random_state=10)
X_val, X_test, Y_val, Y_test = train_test_split(X_assess, Y_assess, test_size=0.5, random_state=10)
print("Y_train, Y_val, Y_test ", Y_train.shape, Y_val.shape, Y_test.shape )
print("X_train, X_val, X_test ", X_train.shape, X_val.shape, X_test.shape)

model = Sequential()
model.add(Dense(12, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(2, activation='softmax'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

h = model.fit(X_train, Y_train, epochs=40, validation_data=(X_val, Y_val), batch_size=32, verbose=1)

scores = model.evaluate(X_test, Y_test)
print("%s: %.2f%%" % (model.metrics_names[1], scores[1]*100))

model_json = model.to_json()

with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights(output_dir + 'model.weights.h5')

plt.rcParams["figure.figsize"] = (12,8)
N = np.arange(0, 40)
plt.style.use("ggplot")
plt.figure()
plt.plot(N, h.history["loss"], label="train_loss")
plt.plot(N, h.history["val_loss"], label="val_loss")
plt.plot(N, h.history['accuracy'], label="train_acc")
plt.plot(N, h.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy")
plt.xlabel("Epoch #")
plt.ylabel("Loss/Accuracy")
plt.legend()
plt.savefig(output_dir + 'Training Loss and Accuracy')

actuals = np.argmax([Y_test.T], axis=1)[0]
Y_predicted = model.predict(X_test)
classes= np.argmax(Y_predicted,axis=1)

cm = confusion_matrix(actuals, classes)

plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig(output_dir + 'Predicted')

target_names = ["No-Diabetes", "Diabetes"]
print(classification_report(actuals, classes, target_names=target_names))
