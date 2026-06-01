import matplotlib.pyplot as plt
from sklearn import datasets, metrics
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# trains a model to read handwritten digits (0-9) using the little
# digits dataset that ships with sklearn. easy first ML project.
# pip install scikit-learn matplotlib


def main():
    # load the 8x8 digit images
    digits = datasets.load_digits()
    n = len(digits.images)

    # flatten each image from 8x8 into one row of 64 numbers
    X = digits.images.reshape(n, -1)
    y = digits.target

    # split into train and test so i can check it on unseen digits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )

    # a support vector machine works really well here
    model = SVC(gamma=0.001)
    model.fit(X_train, y_train)

    # how good is it on the test set
    predicted = model.predict(X_test)
    print(metrics.classification_report(y_test, predicted))
    print("accuracy:", metrics.accuracy_score(y_test, predicted))

    # show the first few test images with what the model guessed
    for i in range(4):
        plt.subplot(1, 4, i + 1)
        plt.imshow(X_test[i].reshape(8, 8), cmap="gray")
        plt.title(f"pred {predicted[i]}")
        plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
