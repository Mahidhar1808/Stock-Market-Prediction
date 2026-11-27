
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from stock_prediction import (
    get_stock_data,
    train_model,
    predict_next_day
)

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="Stock Market Prediction",
    page_icon="📈",
    layout="wide"
)

# ------------------------------------------------
# CUSTOM DASHBOARD TITLE
# ------------------------------------------------

st.title("📈 STOCK MARKET PREDICTION SYSTEM")

st.markdown(
    "### Using Regression and Machine Learning"
)

st.write(
    "This project analyzes historical stock market "
    "data and estimates stock prices using machine learning."
)

st.divider()

# ------------------------------------------------
# SIDEBAR SETTINGS
# ------------------------------------------------

st.sidebar.title("⚙️ Project Settings")

symbol = st.sidebar.text_input(
    "Enter Stock Symbol",
    value="AAPL"
).upper().strip()

st.sidebar.markdown("### Example Companies")

st.sidebar.write("AAPL - Apple")
st.sidebar.write("MSFT - Microsoft")
st.sidebar.write("GOOGL - Google")
st.sidebar.write("TSLA - Tesla")
st.sidebar.write("RELIANCE.NS - Reliance")

predict_button = st.sidebar.button(
    "🔍 Predict Stock Price",
    use_container_width=True
)

# ------------------------------------------------
# MAIN APPLICATION
# ------------------------------------------------

if predict_button:

    if not symbol:

        st.error("Please enter a stock symbol.")

    else:

        try:

            # FETCH DATA

            with st.spinner(
                "Fetching stock data..."
            ):

                data = get_stock_data(symbol)

            # TRAIN MACHINE LEARNING MODELS

            with st.spinner(
                "Training machine learning models..."
            ):

                (
                    linear_model,
                    forest_model,
                    results,
                    X_test,
                    y_test,
                    predictions
                ) = train_model(data)

            st.success(
                "Stock data loaded and models trained successfully!"
            )

            # ----------------------------------------
            # STOCK INFORMATION
            # ----------------------------------------

            st.header(f"📊 Stock Analysis: {symbol}")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Latest Closing Price",
                f"{data['Close'].iloc[-1]:.2f}"
            )

            col2.metric(
                "Total Trading Days",
                f"{len(data)}"
            )

            col3.metric(
                "Latest Trading Date",
                str(data["Date"].iloc[-1].date())
            )

            st.divider()

            # ----------------------------------------
            # HISTORICAL STOCK PRICE
            # ----------------------------------------

            st.header("📈 Historical Stock Prices")

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            ax.plot(
                data["Date"],
                data["Close"],
                label="Closing Price"
            )

            ax.set_title(
                "Historical Stock Market Prices"
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Stock Price")

            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

            st.divider()

            # ----------------------------------------
            # MOVING AVERAGE
            # ----------------------------------------

            st.header("📉 Moving Average Analysis")

            moving_data = data.copy()

            moving_data["MA5"] = (
                moving_data["Close"].rolling(5).mean()
            )

            moving_data["MA10"] = (
                moving_data["Close"].rolling(10).mean()
            )

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            ax.plot(
                moving_data["Date"],
                moving_data["Close"],
                label="Closing Price"
            )

            ax.plot(
                moving_data["Date"],
                moving_data["MA5"],
                label="5-Day Moving Average"
            )

            ax.plot(
                moving_data["Date"],
                moving_data["MA10"],
                label="10-Day Moving Average"
            )

            ax.set_title(
                "Stock Price Moving Average"
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Price")

            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

            st.divider()

            # ----------------------------------------
            # MACHINE LEARNING COMPARISON
            # ----------------------------------------

            st.header(
                "🤖 Machine Learning Model Comparison"
            )

            comparison = pd.DataFrame(
                results
            ).T

            st.dataframe(
                comparison.style.format("{:.4f}"),
                use_container_width=True
            )

            st.caption(
                "Lower MAE and RMSE indicate smaller prediction errors. "
                "Higher R² generally indicates a better fit."
            )

            # ----------------------------------------
            # ACTUAL VS PREDICTED PRICES
            # ----------------------------------------

            st.header(
                "📊 Actual vs Predicted Stock Prices"
            )

            forest_predictions = (
                forest_model.predict(X_test)
            )

            test_dates = data["Date"].iloc[-len(y_test):]

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            ax.plot(
                test_dates,
                y_test.values,
                label="Actual Prices"
            )

            ax.plot(
                test_dates,
                predictions,
                label="Linear Regression"
            )

            ax.plot(
                test_dates,
                forest_predictions,
                label="Random Forest"
            )

            ax.set_title(
                "Actual vs Predicted Stock Prices"
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Stock Price")

            ax.legend()
            ax.grid(True)

            st.pyplot(fig)

            plt.close(fig)

            st.divider()

            # ----------------------------------------
            # NEXT TRADING DAY ESTIMATES
            # ----------------------------------------

            st.header(
                "🔮 Next Trading Day Price Estimates"
            )

            linear_prediction = predict_next_day(
                linear_model,
                data
            )

            forest_prediction = predict_next_day(
                forest_model,
                data
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Linear Regression Estimate",
                f"{linear_prediction:.2f}"
            )

            col2.metric(
                "Random Forest Estimate",
                f"{forest_prediction:.2f}"
            )

            st.info(
                "These are experimental machine learning estimates. "
                "They are not guaranteed future stock prices."
            )

            st.divider()

            # ----------------------------------------
            # DOWNLOAD STOCK DATA
            # ----------------------------------------

            st.header(
                "📥 Download Stock Market Dataset"
            )

            csv = data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Stock Data CSV",
                data=csv,
                file_name=f"{symbol}_stock_data.csv",
                mime="text/csv"
            )

            # ----------------------------------------
            # DOWNLOAD MODEL COMPARISON
            # ----------------------------------------

            comparison_csv = comparison.to_csv().encode(
                "utf-8"
            )

            st.download_button(
                label="Download Model Comparison",
                data=comparison_csv,
                file_name=f"{symbol}_model_comparison.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )

# ------------------------------------------------
# DEFAULT HOME PAGE
# ------------------------------------------------

else:

    st.info(
        "Enter a stock symbol in the sidebar "
        "and click Predict Stock Price."
    )

    st.header("🚀 Project Features")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            ### 📊 Data Analysis

            - Historical stock data
            - Stock price visualization
            - Moving average analysis
            - Dataset downloading
            """
        )

    with col2:

        st.markdown(
            """
            ### 🤖 Machine Learning

            - Linear Regression
            - Random Forest Regression
            - Model performance comparison
            - Next trading day estimates
            """
        )

    st.divider()

    st.subheader("Project Information")

    st.write(
        "**Project:** Stock Market Prediction "
        "Using Regression and Machine Learning"
    )

    st.write("**Programming Language:** Python")

    st.write(
        "**Libraries:** Pandas, NumPy, Matplotlib, "
        "Scikit-learn, Streamlit and YFinance"
    )

    st.caption(
        "Developed for educational purposes."
    )
