
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from streamlit_drawable_canvas import st_canvas


# 1. Page configuration
st.set_page_config(
    page_title="MNIST Digit Recognizer",
    page_icon="✍️",
    layout="wide"
)


# 2. Load trained ANN model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("mnist_ann.keras")


try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# 3. Application heading
st.title("✍️ Handwritten Digit Recognizer")

st.write(
    "Draw a digit between 0 and 9 "
    "and let our ANN recognise it!"
)

st.divider()


# 4. Create drawing canvas
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

col1, col2 = st.columns(2)

with col1:

    st.subheader("Draw your digit")

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 0)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key=f"canvas_{st.session_state.canvas_key}"
    )

    predict_button = st.button(
        "Predict Digit",
        use_container_width=True
    )

    clear_button = st.button(
        "Clear Canvas",
        use_container_width=True
    )


# 5. Clear canvas
if clear_button:
    st.session_state.canvas_key += 1
    st.rerun()


# 6. Make prediction
if predict_button:

    if canvas_result.image_data is None:

        st.warning("Please draw a digit first!")

    else:

        # Convert canvas into a PIL image
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        )

        # Convert to grayscale
        image = image.convert("L")

        # Find the handwritten digit
        image = image.point(
            lambda pixel: 255 if pixel > 30 else 0
        )

        bounding_box = image.getbbox()

        if bounding_box is None:

            st.warning("Please draw a digit before predicting!")

        else:

            # Crop the digit
            image = image.crop(bounding_box)

            # Resize proportionally to fit within 20x20
            image.thumbnail(
                (20, 20),
                Image.Resampling.LANCZOS
            )

            # Create a 28x28 black image
            final_image = Image.new(
                "L",
                (28, 28),
                0
            )

            # Place digit at the centre
            x_position = (28 - image.width) // 2
            y_position = (28 - image.height) // 2

            final_image.paste(
                image,
                (x_position, y_position)
            )

            # Convert image into NumPy array
            image_array = np.array(final_image)

            # Normalize pixel values
            image_array = image_array / 255.0

            # Flatten image
            image_array = image_array.reshape(1, 784)

            # ANN prediction
            prediction = model.predict(
                image_array,
                verbose=0
            )

            # Find predicted digit
            predicted_digit = np.argmax(prediction)

            # Calculate confidence
            confidence = np.max(prediction) * 100

            # 7. Display results
            with col2:

                st.subheader("Recognition Result")

                st.success(
                    f"Predicted Digit: {predicted_digit}"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader("Prediction Probabilities")

                st.bar_chart(
                    prediction[0]
                )

                st.write(
                    "The ANN compares the probabilities "
                    "of all 10 possible digits."
                )


# 8. Footer
st.divider()

st.caption(
    "Built using TensorFlow, ANN, NumPy and Streamlit ❤️"
)
