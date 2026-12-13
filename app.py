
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


# 3. Preprocess drawing
def preprocess_digit(canvas_data):

    # Convert canvas data into PIL image
    image = Image.fromarray(
        canvas_data.astype("uint8")
    ).convert("RGBA")

    # Extract white drawing from transparent/black background
    red, green, blue, alpha = image.split()

    # Convert to grayscale
    image = Image.merge(
        "RGB",
        (red, green, blue)
    ).convert("L")

    # Remove very faint background pixels
    image = image.point(
        lambda pixel: pixel if pixel > 30 else 0
    )

    # Find digit boundaries
    bounding_box = image.getbbox()

    if bounding_box is None:
        return None

    # Crop digit
    image = image.crop(bounding_box)

    # Resize to fit within 20x20
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 black image
    final_image = Image.new(
        "L",
        (28, 28),
        0
    )

    # Place resized digit approximately at centre
    x_position = (28 - image.width) // 2
    y_position = (28 - image.height) // 2

    final_image.paste(
        image,
        (x_position, y_position)
    )

    # Convert image into NumPy array
    image_array = np.array(
        final_image,
        dtype=np.float32
    )

    # Calculate centre of mass
    total_mass = np.sum(image_array)

    if total_mass > 0:

        rows, columns = np.indices(
            image_array.shape
        )

        center_x = np.sum(
            columns * image_array
        ) / total_mass

        center_y = np.sum(
            rows * image_array
        ) / total_mass

        # Shift centre of mass towards (13.5, 13.5)
        shift_x = int(round(13.5 - center_x))
        shift_y = int(round(13.5 - center_y))

        # Translate image without wrapping pixels
        shifted = np.zeros_like(image_array)

        source_x1 = max(0, -shift_x)
        source_x2 = min(28, 28 - shift_x)

        source_y1 = max(0, -shift_y)
        source_y2 = min(28, 28 - shift_y)

        target_x1 = max(0, shift_x)
        target_x2 = min(28, 28 + shift_x)

        target_y1 = max(0, shift_y)
        target_y2 = min(28, 28 + shift_y)

        shifted[
            target_y1:target_y2,
            target_x1:target_x2
        ] = image_array[
            source_y1:source_y2,
            source_x1:source_x2
        ]

        image_array = shifted

    # Normalize pixel values
    image_array = image_array / 255.0

    # Flatten image
    image_array = image_array.reshape(1, 784)

    return image_array, Image.fromarray(
        (image_array.reshape(28, 28) * 255).astype("uint8")
    )


# 4. Application heading
st.title("✍️ Handwritten Digit Recognizer")

st.write(
    "Draw a digit between 0 and 9 "
    "and let our Artificial Neural Network recognise it!"
)

st.divider()


# 5. Create drawing canvas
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


# 6. Clear canvas
if clear_button:
    st.session_state.canvas_key += 1
    st.rerun()


# 7. Prediction
if predict_button:

    if canvas_result.image_data is None:

        st.warning("Please draw a digit first!")

    else:

        result = preprocess_digit(
            canvas_result.image_data
        )

        if result is None:

            st.warning("Please draw a digit first!")

        else:

            image_array, processed_image = result

            prediction = model.predict(
                image_array,
                verbose=0
            )[0]

            predicted_digit = int(
                np.argmax(prediction)
            )

            confidence = float(
                np.max(prediction) * 100
            )

            with col2:

                st.subheader("Processed Image")

                st.image(
                    processed_image,
                    caption="28 × 28 image sent to ANN",
                    width=180
                )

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
                    {
                        "Probability": prediction
                    }
                )

                st.write(
                    "The ANN calculates probabilities "
                    "for all ten possible digits."
                )


# 8. Footer
st.divider()

st.caption(
    "Built using TensorFlow, ANN, NumPy and Streamlit ❤️"
)
