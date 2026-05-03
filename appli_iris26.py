import streamlit as st
import pandas as pd
import pickle

st.sidebar.image("https://cdn.britannica.com/39/91239-004-44353E32/Diagram-flowering-plant.jpg")

st.image("https://www.ehtp.ac.ma/wp-content/uploads/2022/03/logo2@2x-600x139.png")
st.title("EHTP-MSDE : ML Course")
st.header("Iris Flower prediction app")

st.caption("this app predicts the flower type")

option = st.selectbox('how would you like to use a prediction model',['','Input parameters directy','load a csv file'])

def show_result():
    model_iris=pickle.load(open(r'C:\Users\Admin\01_ipynb\02_MSDE_Course\MSDE7\MSDE7_ML\10_Labs_deploiement\Streamlit\modeliris7.pkl','rb'))
    st.header('Prediction :')
    st.write(model_iris.predict(df))
    st.header('Prediction probability:')
    st.write(model_iris.predict_proba(df))

if option=='Input parameters directy' :
    sl=st.sidebar.slider('Sepal length : ', 1.0, 10.0,5.)
    sw=st.sidebar.slider('Sepal width : ', 1.0, 10.0,3.)
    pl=st.sidebar.slider('Petal length : ', 0.1, 7.0,3.)
    pw=st.sidebar.slider('Petal width : ', 0.1, 7.0,1.)
    df=pd.DataFrame({'sepal_length':sl, 'sepal_width':sw, 'petal_length':pl, 'petal_width':pw},index=[0])
    st.header("input user data : ")
    st.write(df)
    show_result()
elif option=='load a csv file' :
    fcsv=st.file_uploader('load a csv file :',"csv")
    if fcsv is not None:
        df=pd.read_csv(fcsv, header=None)
        st.write(df)
        show_result()
    
    