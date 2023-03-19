from treatment_and_evaluation import *

# Commas in numeric values
def treat_commas():
    '''
    treat commas as a separator in numeric values (eg. 23,4 instead of 23.4)

    return features to exclude and the treated database
    '''
    g = NITIDA.columns.to_series().groupby(NITIDA.dtypes).groups


    treated_nitida_1 = NITIDA.copy()
    features_exclude = []
    # TODO passar features para tratamento_geral.py

    # Passa por cada uma das colunas e tenta substituir a vírgula como ponto. caso não seja possível, salvar as colunas em um vetor.
    for item in ['Peso.ATUAL.estudante', 'idade.gestacional', 'Altura.ATUAL.estudante', 'cigarros.por.dia','HF.1grau.Transtornos', 'HF.2grau.Transtornos', 'HD.prévia.paciente.1','Medicação.Descrição', 'CCEB_Classe.2008', 'CCEB.2015_Classe', 'BDI.mãe.16', 'BDI.mãe.18', 'IGT_Baralho_vantajoso']:
        try:
            treated_nitida_1[item] = NITIDA[item].str.replace(',', '.').astype(float)
        except:
            features_exclude.append(item)
            pass

    return features_exclude, treated_nitida_1


# Exclude unwanted columns
def exclude_columns(features_exclude, treated_nitida_1):
    '''
    exclude features and questionaires that are deemed unusable
    applies One Hot Encoding

    returns treated database
    '''


    exclude = []
    for item in EXCLUDE + LONG_QUESTIONAIRES + FAMILY_DATA + DATES + SUMS + features_exclude :
        exclude = [*exclude, *NITIDA.filter(regex=item).columns]

    exclude_socials = exclude.copy()
    for item in SOCIAL_DATA:
        exclude_socials = [*exclude_socials, *NITIDA.filter(regex=item).columns]

    treated_nitida_2 = treated_nitida_1.drop(exclude_socials, axis=1)


    # tratar dados faltantes to IDATE (nele o dado faltante está sendo tratado como 0)
    IDATE_columns = treated_nitida_2.dropna(axis=1).drop('TDAH', axis=1).columns
    treated_nitida_2[IDATE_columns] = treated_nitida_2[IDATE_columns] - 1

    # dados tratados s/ dados sociais
    treated_nitida_socials =  treated_nitida_2
    nitidaSociaisS_OHE   =  treated_nitida_2

    present_categorical = [item for item in CATEGORICAL if item not in exclude_socials]
    for item in present_categorical:
        if item in treated_nitida_socials.columns.values:
            treated_nitida_socials = OHEDatabase(item, treated_nitida_socials, debug=True)
        else: print(item + ' não está presente sociais')

    return treated_nitida_socials

