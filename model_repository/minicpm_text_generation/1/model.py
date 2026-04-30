import torch
import triton_python_backend_utils as pb_utils
from PIL import Image
from transformers import AutoModel, AutoTokenizer
import numpy as np
from transformers import MarianMTModel, MarianTokenizer


class TritonPythonModel:
    def initialize(self, args):
        """`initialize` is called only once when the model is being loaded.
        Implementing `initialize` function is optional. This function allows
        the model to initialize any state associated with this model.

        Parameters
        ----------
        args : dict
            Both keys and values are strings. The dictionary keys and values are:
            * model_config: A JSON string containing the model configuration
            * model_instance_kind: A string containing model instance kind
            * model_instance_device_id: A string containing model instance device ID
            * model_repository: Model repository path
            * model_version: Model version
            * model_name: Model name
        """

        device_id = int(args["model_instance_device_id"])
        self.device = torch.device(type="cuda", index=device_id)

        self.model = AutoModel.from_pretrained('openbmb/MiniCPM-V-2_6-int4',
                                               trust_remote_code=True,
                                               attn_implementation='flash_attention_2',
                                               device_map=self.device,
                                               torch_dtype=torch.bfloat16
                                               ).eval()
        self.model = torch.compile(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained('openbmb/MiniCPM-V-2_6-int4',
                                                       trust_remote_code=True)

        # Initialize MarianMTModel for translation
        self.translation_tokenizer = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-en-ar')
        self.translation_model = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-en-ar')

    @torch.inference_mode()
    @torch.amp.autocast(device_type="cuda")
    def execute(self, requests):
        """`execute` must be implemented in every Python model. `execute`
        function receives a list of pb_utils.InferenceRequest as the only
        argument. This function is called when an inference is requested
        for this model.

        Parameters
        ----------
        requests : list
            A list of pb_utils.InferenceRequest

        Returns
        -------
        list
            A list of pb_utils.InferenceResponse. The length of this list must
            be the same as `requests`
        """

        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
            image = np.squeeze(image, axis=0)
            image = Image.fromarray(image).convert('RGB')

            # Set of images
            # image_tensor = pb_utils.get_input_tensor_by_name(request, "image").as_numpy()
            # image_tensor = np.squeeze(image_tensor, axis=0)
            # images = [Image.fromarray(image_tensor[i]).convert('RGB') for i in range(image_tensor.shape[0])]

            question = pb_utils.get_input_tensor_by_name(request, "question").as_numpy().item().decode('utf-8')

            msgs = [{'role': 'user', 'content': [image, question]}]

            answer = self.model.chat(image=None, msgs=msgs, tokenizer=self.tokenizer)

            # Translate the answer to Arabic
            answer_ar = self.translate_to_arabic(answer)

            answer_bytes = np.array([answer], dtype=np.object_)
            answer_ar_bytes = np.array([answer_ar], dtype=np.object_)

            responses.append(
                pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("answer", answer_bytes),
                                                           pb_utils.Tensor("answer_ar", answer_ar_bytes)])
            )

        return responses

    def translate_to_arabic(self, text):
        """Translates the given text to Arabic using MarianMTModel."""
        inputs = self.translation_tokenizer(text, return_tensors="pt", padding=True)
        translated = self.translation_model.generate(**inputs)
        translated_text = self.translation_tokenizer.decode(translated[0], skip_special_tokens=True)
        return translated_text
