import pandas as pd

def select_especialist_questinaires(treated_nitida_socials):
    '''
    filter questionaires that requires a specialist to apply
    '''
    # TODO mover para tratamento_geral.py
    ksads = treated_nitida_socials.filter(regex='KSADS').columns
    cars = treated_nitida_socials.filter(regex='CARS').columns

    treated_nitida_socials = treated_nitida_socials.drop(ksads, axis=1).drop(cars,axis=1)
    return treated_nitida_socials

def select_most_important_atributes(no_ksads_binarized, standart_deviation=2):
    '''
    Select most important atributes based on the contribution that they have to the predictions

    uses n standart deviations from the mean as a base

    '''
    prediction_and_contribution = no_ksads_binarized[2].predict_and_contrib(no_ksads_binarized[3])


    df_interpretations = pd.DataFrame(prediction_and_contribution[1], columns=no_ksads_binarized[1].feature_names)

    columns_selection = df_interpretations.abs().mean().where(df_interpretations.abs().mean() > standart_deviation*df_interpretations.abs().std()).dropna().sort_values().index

    # adicionar valores correspondentes às columns de intersessão
    # print(no_ksads_binarized[1].feature_names)
    for feature in columns_selection:
        if  ' x ' in feature:
            columns_selection.remove(feature)
            feature0, feature1 = feature.split(' x ')   
            columns_selection.append(feature0)
            columns_selection.append(feature1)
    columns_selection = list(dict.fromkeys(columns_selection))
    return columns_selection