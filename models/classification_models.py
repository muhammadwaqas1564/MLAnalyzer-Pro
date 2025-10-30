# models/classification_models.py
import matplotlib.pyplot as plt
import os
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def decision_tree_classification(X_train, X_test, y_train, y_test, X, le, upload_folder):
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    plt.figure(figsize=(10,6))
    plot_tree(model, filled=True, feature_names=X.columns, class_names=[str(c) for c in le.classes_])
    plot_path = os.path.join(upload_folder, 'decision_tree.png')
    plt.savefig(plot_path)
    plt.close()

    return acc, plot_path


def knn_classification(X_train, X_test, y_train, y_test, upload_folder):
    acc_dict = {}
    for k in [3, 5, 7]:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        acc_dict[k] = accuracy_score(y_test, knn.predict(X_test))

    plt.figure()
    plt.plot(list(acc_dict.keys()), list(acc_dict.values()), marker='o')
    plt.title('K vs Accuracy (KNN)')
    plt.xlabel('K')
    plt.ylabel('Accuracy')
    plot_path = os.path.join(upload_folder, 'knn_plot.png')
    plt.savefig(plot_path)
    plt.close()

    return max(acc_dict.values()), plot_path
