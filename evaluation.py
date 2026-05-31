# ROC curve


# roc curve and auc on an imbalanced dataset
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from matplotlib import pyplot


def my_roc_curve(ebm, SNAP_train, SNAP_test, ADHD_train, ADHD_test):
 

    # generate a no skill prediction (majority class)
    ns_probs = [0 for _ in range(len(ADHD_test))]
    # fit a model
        # model = LogisticRegression(solver='lbfgs')
        # model.fit(SNAP_train, ADHD_train)
    # predict probabilities
    lr_probs = ebm.predict_proba(SNAP_test)
    # keep probabilities for the positive outcome only
    lr_probs = lr_probs[:, 1]
    # calculate scores
    ns_auc = roc_auc_score(ADHD_test, ns_probs)
    lr_auc = roc_auc_score(ADHD_test, lr_probs)
    # summarize scores
    print('No Skill: ROC AUC=%.3f' % (ns_auc))
    print('EBM: ROC AUC=%.3f' % (lr_auc))
    # calculate roc curves
    ns_fpr, ns_tpr, _ = roc_curve(ADHD_test, ns_probs)
    lr_fpr, lr_tpr, _ = roc_curve(ADHD_test, lr_probs)
    # plot the roc curve for the model
    pyplot.plot(ns_fpr, ns_tpr, linestyle='--', label='No Skill')
    pyplot.plot(lr_fpr, lr_tpr, marker='.', label='EBM')
    # axis labels
    pyplot.xlabel('False Positive Rate')
    pyplot.ylabel('True Positive Rate')
    # show the legend
    pyplot.legend()
    # show the plot
    pyplot.show()

    #Precision Recall Curve (better for unbalaced data)

# precision-recall curve and f1 for an imbalanced dataset
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import f1_score
from sklearn.metrics import auc
from matplotlib import pyplot

def my_precision_recall_curve(ebm, SNAP_train, SNAP_test, ADHD_train, ADHD_test):

    # # split into train/test sets
    # SNAP_train, SNAP_test, SNAP_test, ADHD_test = train_test_split(X, y, test_size=0.5, random_state=2)
    # # fit a model
    # model = LogisticRegression(solver='lbfgs')
    # model.fit(SNAP_train, SNAP_test)
    # predict probabilities
    lr_probs = ebm.predict_proba(SNAP_test)
    # keep probabilities for the positive outcome only
    lr_probs = lr_probs[:, 1]
    # predict class values
    yhat = ebm.predict(SNAP_test)
    # calculate precision and recall for each threshold
    lr_precision, lr_recall, _ = precision_recall_curve(ADHD_test, lr_probs)
    # calculate scores
    lr_f1, lr_auc = f1_score(ADHD_test, yhat), auc(lr_recall, lr_precision)
    # summarize scores
    print('EBM: f1=%.3f auc=%.3f' % (lr_f1, lr_auc))
    # plot the precision-recall curves
    no_skill = len(ADHD_test[ADHD_test==1]) / len(ADHD_test)
    pyplot.plot([0, 1], [no_skill, no_skill], linestyle='--', label='No Skill')
    pyplot.plot(lr_recall, lr_precision, marker='.', label='EBM')
    # axis labels
    pyplot.xlabel('Recall')
    pyplot.ylabel('Precision')
    # show the legend
    pyplot.legend()
    # show the plot
    pyplot.show()