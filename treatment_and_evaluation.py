
from random import randint
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['figure.figsize'] = [10, 5]

# Metric Evaluation
from sklearn.metrics import f1_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

from sklearn.model_selection import train_test_split

# EBM
from interpret.glassbox import ExplainableBoostingClassifier
from interpret import show

#################### DATA TYPES ###################################

COMMON_FEATURE_NAMES = ["ASRS",        # Adult Self Report Scale
                        "BDI",          # Inventário de Depressao de Beck
                        "CARS",         # Child Autism Rating Scale
                        "CBCL",         # Child Behavior Checklist
                        "CCEB",         # Critério de Classificação Econômica Brasil
                        "CPT",          # (Conners) Continuous Performance Test
                        "Dígitos",      # teste digitos span
                        "FDT",          # Teste Clínico dos Cinco Dígitos
                        "gravidez",     # info da gravidez
                        "IDATE",        # Inventário de Ansiedade Traço-Estado
                        "IGT",          # Iowa Gambling Task
                        "IRS",          # Interaction Rating Scale
                        "KSADS",        # Kids Schedule for Affective Disorders and Schizophrenia for School Age Children
                        "QEPD",         # 
                        "QEDP",         # Questionário de Estilos e Dimenções Parentais
                        "QSD",          # Questionário de situações Domésticas 
                        "Raven",        # teste de inteligencia raven
                        "SNAP.prof",    #
                        "SNAP",         # Swanson, Nolan, and Pelham rating scale
                        "TConduta", 
                        "TDE",          # Teste de Desempenho Escolar
                        "TEA.DSM5",     # Transtorno do Espectro do Autismo - Manual estatístico de diagnóstico de Transtornos Mentais 5a. Edição 
                        "Telomere",     # Telômero (cromossomo)
                        "TD.auc"]       # remover

COMMORBITIES = ["Enurese", "Encoprese", "TOD", "TC", "Pânico", "TAS", "Fobia.Social", "Ago.FE", "TAG", "TOC", "Tiques", "Depressão", "Mania", "Psicose","TEPT", "Anorexia", "Bulimia", "Fumo", "Alcool", "TEA"]

FAMILY_DATA = ["Mora.Com.Quem", "Numero.Parceiros.Mãe", "Numero.Parceiros.Pai", "Religiao", "Estado.civil", "Escolaridade", "Pai.biologico", "Pai.biologico", "gravidez.planejada"]

SOCIAL_DATA = ["Religiao", "Tipo_escola", "Tipo.escola", "CCEB"]

INFORMANT = ["Informante", "informante"]

LONG_QUESTIONAIRES = ["raven", "Raven", "digitos", "Dígitos", "FDT", "CPT", "IGT", "Vocabulário.Edição.WISC" ]

NOT_CLEAR = ["CBCL_113", "CBCL.doença", "ASRS.mãe.prejuízo.funcional", "gravidez.preferencia.sexo", ".T.m." ]

EXCLUDE = [*INFORMANT, *NOT_CLEAR, ".antes.", "TDE", "CPT", "DSM5", "estado", "traço", "IRS", "TConduta", "Telomere", "anamnese.preenchida.por", "Check", "TDAH.subtipo", "Origem", "Instituição", "Data_aplicação", "Idade_anos", "Anamnese.preenchida.por", "TD.auc" ]

CATEGORICAL = ["Medicação.Atual", "Origem", "Instituição", "TDAH.subtipo",  "Diagnóstico.relatado", "CCEB.2015_Classe"]

SUMS = ["IDATE.mãe.Estado", "IDATE.mãe.Traço", "IDATE.pai.Estado", "IDATE.pai.Traço", "CBCL_Other", "COMPETÊNCIA.SOCIAL", "TotalScore", "total", "Classification", "Raven.Z", "CBCL_TEA_DOI:10.1177/1362361312448855", "Vocabulário.WISC.EP", "soma", "Soma", "QEPD", "Total Score", "sintoma", "T score", "TScore", "T Score", "SOMA"]

CBCL_ORDINAL = ["CBCL.esporte." , "CBCL.atividades." , "CBCL.organização." , "CBCL.tarefas." , "CBCL.interação." , "CBCL.desempenho." , "CBCL.amigos"]

SNAP_ORDINAL = ["SNAP." + str(i) for i in list(range(1,25))]

FEATURES_ORDINAL = ["idade_meses", "sono.em.horas", "numero.de.irmaos", 'comprimento.nascimento.cm']

QUESTIONAIRES_ORDINAL = ["ASRS.mãe", "ASRS.pai", "BDI.mãe", "BDI.pai", *CBCL_ORDINAL, *SNAP_ORDINAL, "IRS" ]

ORDINALS = [*FEATURES_ORDINAL, *QUESTIONAIRES_ORDINAL]

MONTH_COLUMN = "Data_aplicação"

SPECIAL_TREATMENT =  ["TEA DSM5 A",
                        "TEA DSM5 B"
                        ]

DATES = ['Data_aplicação', 'Data_nascimento']

MISSING_VALUES = [1111, "#VALOR", "#REF!", "nan"]

################# PATHS ######################

DATAPATH = "G:\\Drives compartilhados\\MED-DCC\\Outros_Projetos\\TDAH\\"
NITIDA = pd.read_excel(DATAPATH + 'nitida24dez2020_preprocessed.xlsx', na_values=MISSING_VALUES)

CSV = "results\\analisys\\"
RESULTS = "results\\"
TREATED = RESULTS + "treated\\"

################# FUNCOES #######################

def OHEDatabase(column, database, debug=False):
    '''
    apply one hot encode  to the database, 

    returns a copy of the database
    '''
    databaseCpy = database.copy()
    dummies = pd.get_dummies(databaseCpy[column], prefix=column)
    databaseCpy = databaseCpy.drop([column], axis=1)
    databaseCpy = databaseCpy.join(dummies)

    # check if all dummie columns (categorical data) are in database
    if debug:
        dummies_columns = dummies.columns.values
        print("column continua da base da data:" +
            str(column in databaseCpy.columns)
        )
        #print(databaseCpy[[column, *dummies_columns]])
        novas_columns = databaseCpy.columns.values
        print("todas as columns foram adicionadas: " + str(all(item in novas_columns for item in dummies_columns)))
    return databaseCpy

def treat_data(file, nan = -1, save=False, name=None, re=True, seed=7, test_size = 0.33, bin = False):
    '''
    Treat missing data and divide database in test and train
    '''

    # Name of the file in case of saving treated database (don't alter the data)
    if not name:
        if bin:
            name = TREATED + "data_tratados_" + str(abs(nan)) + "_bin.csv"
        else:
            name = TREATED + "data_tratados_" + str(abs(nan)) + ".csv"
    else:
        name = TREATED + name

    # separate wich feature is or not ordinal (don't alter the data)
    ordinals = []
    for item in ORDINALS:
        ordinals = [*ordinals, *file.filter(regex=item).columns]
    ordinals = file.nunique().where(file.nunique() < 11).dropna().copy().index # TODO averiguar o dropna

    # sum 1 to all ordinal values (eliminates 0, once it will be used for the missing data)
    treated_database = file.copy()
    if(nan == 0): 
        for item in ordinals:
            treated_database[item] += 1
    treated_database = treated_database.fillna(nan)

    # separate ADHD diagnosis as a target feature
    ADHD = treated_database['ADHD']
    if save:
        treated_database.to_csv(name)
    treated_database = treated_database.drop('ADHD', axis=1)


    if not re:
        return

    
    # split data into train and test sets
    data0_train, data0_test, ADHD_train, ADHD_test = train_test_split(treated_database.astype('float64'), ADHD, test_size=test_size, random_state=seed)

    return data0_train, data0_test, ADHD_train, ADHD_test



def binarize_values(dataframe, drop='QSD.severidade'):
    '''
    receives a database and returns it with only 0, 1 values. 
    (except for que values that should not be binarized like age etc)
    '''

    df = dataframe.drop(list(dataframe.filter(regex=drop)),axis=1).copy()
    
    Valor0 = df.min().where(df.min() == 0).dropna().copy() # TODO Avaliar o dropna
    Valor1 = df.min().where(df.min() > 0).dropna().copy() # TODO Avaliar o dropna


    # separate binary questions
    nuniqueMore2 = df.nunique().where(df.nunique() >= 3).dropna().copy() # TODO avaliar o dropna
    # separate questionaires that should be binarized 
    nuniqueLess10 = df.nunique().where(df.nunique() < 11).dropna().copy() # TODO avaliar o dropna
    # separeta questions that should not be binarized 
    nuniqueMore10 = df.nunique().where(df.nunique() > 11).dropna().copy()

    colunas1 = Valor1.index.intersection(nuniqueLess10.index)
    colunas0 = Valor0.index.intersection(nuniqueLess10.index).append(colunas1) # TODO append depois para ficar mais legível


    # df[colunas1] = df[colunas1].where((df[colunas1] != 1 ), 0)
    
    df[colunas1] = df[colunas1] - 1
    df[colunas0] = df[colunas0].where(((df[colunas0] < 1) | (pd.isna(df[colunas0]))), 1)

    

    return df.drop(nuniqueMore10.index, axis=1)



# avalia o model de um classificador, imprime os resultados e retorna as visualizações
def evaluate_model(data, nan, model_str, classification_str, save=False, OHE= True, seed = 7, bin = False, name = None): 
    '''
    Evaluates the classification model and print the restults

    returns the interpretations ascell as the model, test, predictions and target values
    '''
    ADHD = data["ADHD"]

    # TODO substituir por teste por validação
    train, test, trainADHD, testADHD = treat_data(data, nan, save=save,seed=seed, bin = bin)


    if model_str == 'EBM': # TODO otimizar hiperparametros NATAN
        model = ExplainableBoostingClassifier() # TESTE HIPERPARÂMETRO
    model.fit(train, trainADHD)
    predictions = model.predict(test)

    print(model_str + classification_str + 'são:')
    
    # Calcular métricas Métricas 
    # TODO, check binary flag e calcular especificidade
    precision, recall, Fscore, Suport = precision_recall_fscore_support(testADHD, predictions, average=None, pos_label=1)

    # TODO, Gerar matriz de confusão NATAN
    tn, fp, fn, tp = confusion_matrix(testADHD, predictions).ravel()
    print("         pos | neg")
    print("pred_pos: %02d | %02d"% (tp, fp))
    print("pred_neg: %02d | %02d"% (fn, tn))
    
    # TODO, melhorar tabelinha
    accuracy = accuracy_score(testADHD, predictions)
    print("Acurácia: %.2f" % (accuracy))
    print("Suporte: positivo - %d, negativo - %d" % (Suport[1], Suport[0]))
    print('PPV (precision) | Sensibilidade(Recall) |  Especificidade   | F1')
    print("%.2f            |          %.2f         |        %.2f       | %.2f" %(precision[1], recall[1], recall[0], Fscore[1]))
    

    model_global = model.explain_global()
    model_local = model.explain_local(test, testADHD)
    
    return model_global, model_local, model, test, predictions, testADHD


# faz o bootstrap e retorna um array das métricas f1
def bootstrap(predictions, testADHD, n_iterations=100, nan=0, OHE=True):
    '''
    does bootstrap and returns f1 metrics
    '''
    stats0 = list()
    index = np.arange(len(predictions))        
    for i in range(n_iterations):
        indexBoot = np.random.choice(index, replace=True, size=len(predictions))
        
        #TODO  trocar métrica de acurácia 
        f1 = f1_score(testADHD.to_numpy()[indexBoot], predictions[indexBoot], average=None)[1]
        stats0.append(f1)
    return stats0




# Roda a avaliação 
def evaluate_models(treated_data, untreated_data, model = 'EBM', save=False, name=None, binarize=False, n_iterations=500, printBoxPlot=True):
    # model -> dummie #TODO adicionar a implementação p/ outro models

    ADHD = treated_data["ADHD"]
    if binarize== True:
        copy_treated_data = binarize_values(treated_data).copy()
        copy_untreated_data = binarize_values(untreated_data).copy()
    else:
        copy_treated_data = treated_data.copy()
        copy_untreated_data = untreated_data.copy()

    

    ebm_global0, ebm_local0, ebm0, test0, predictions0, testADHD0 = evaluate_model(copy_treated_data, 0, model, ' com 0 como Nan ', save=save, bin= binarize, name = name)
    if bootstrap:
        stats0 = bootstrap(predictions0, testADHD0, n_iterations, nan=0, OHE = True)
    print('-----------------------------------------------------------------------')

    ebm_global1, ebm_local1, ebm1, test1, predictions1, testADHD1 = evaluate_model(copy_treated_data, -1, model, ' com -1 como Nan ',save=save, bin = binarize, name = name)
    if bootstrap:
        stats1 = bootstrap(predictions1, testADHD1, n_iterations, nan=-1, OHE = True)
    
    print('-----------------------------------------------------------------------')

    ebm_global2, ebm_local2, ebm2, test2, predictions2, testADHD2 = evaluate_model(copy_untreated_data.fillna(-1), -1, model, ' com -1 como Nan e sem OHE ',save=False, OHE=False, bin = binarize, name = name)
    if bootstrap:
        stats2 = bootstrap(predictions2, testADHD2, n_iterations, nan=-1, OHE = False)
    print('-----------------------------------------------------------------------')

    if False:
        print("Boxplot entalhado da métrica F1")
        df = pd.DataFrame([stats0, stats1, stats2]).transpose()
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.grid()
        ax.boxplot(df, notch = True, labels=['Na = 0', 'Na=-1', 'Na=-1 Sem OHE'])
    return  [ebm_global0, ebm_local0, ebm0, test0, stats0, [testADHD0.to_numpy(), predictions0]],\
            [ebm_global1, ebm_local1, ebm1, test1, stats1, [testADHD1.to_numpy(), predictions1]],\
            [ebm_global2, ebm_local2, ebm2, test2, stats2, [testADHD2.to_numpy(), predictions2]]

