from fastapi import FastAPI

app = FastAPI(
    title="Package Delivery Delay Prediction API",
    description="REST API untuk prediksi keterlambatan pengiriman paket menggunakan Machine Learning.",
    version="1.0.0"
)