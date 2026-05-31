import pandas as pd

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
SNAP_ADHD = pd.read_excel("D:\\OneDrive - Universidade Federal de Minas Gerais\\01_pesquisa\\TDAH\\Base de Dados Eduardo\\ADHD_SNAP.xlsx")
TREATED_NITIDA = pd.read_csv('D:\\OneDrive - Universidade Federal de Minas Gerais\\01_pesquisa\\TDAH\\Base de Dados Eduardo\\nitida_treated.csv')

CSV = "results\\analisys\\"
RESULTS = "results\\"
TREATED = RESULTS + "treated\\"

