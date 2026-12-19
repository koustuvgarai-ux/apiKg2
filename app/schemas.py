# from pydantic import BaseModel, Field


# class PredictionRequest(BaseModel):

#     features: list[
#         float
#     ] = Field(
#         min_length=4,
#         max_length=4
#     )


# class PredictionResponse(BaseModel):

#     prediction: int

#     message: str



from pydantic import BaseModel


class PredictionResponse(BaseModel):

    prediction: int

    message: str
