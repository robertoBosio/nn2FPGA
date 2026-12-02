from onnx import helper
from qonnx.core.modelwrapper import ModelWrapper
import numpy as np
from nn2fpga.compiler.core.tensor_type import require_tensor_type
from nn2fpga.compiler.core.tensor_layout import require_tensor_layout
from nn2fpga.compiler.core.tensor_fifo import TensorFifo
from nn2fpga.compiler.custom_op.hlskernel import HLSKernel
from nn2fpga.compiler.custom_op.op_base import NN2FPGAOp
from nn2fpga.compiler.utils.codegen_utils import (
    HLSCodegen,
    cpp_function,
    cpp_object,
)
import logging
logger = logging.getLogger(__name__)

class StreamingLineBuffer(NN2FPGAOp):
    """ Node producing a streaming window. """

    def get_nodeattr_types(self):
        return {
            "kernel_shape": ("ints", True, [1, 1]),
            "strides": ("ints", True, [1, 1]),
            "pads": ("ints", True, [0, 0, 0, 0]),
            "dilation": ("ints", True, [1, 1]),
            
            # Custom attributes for unroll factors
            "channel_unroll": ("i", False, 1),
            "width_unroll": ("i", False, 1),

            # Custom attributes for input/output streams
            "in_stream_array": ("i", False, 1),
            "out_stream_array": ("i", False, 1),
            "in_word_array": ("i", False, 1),
            "out_word_array": ("i", False, 1),

            # Padding value
            "pad_value": ("f", False, 0.0),
        }

    def make_shape_compatible_op(self, model):
        node = self.onnx_node
        return helper.make_node(
            "Identity",
            [node.input[0]],
            [node.output[0]],
            name=f"{node.name}_shape_compatible",
        )

    def infer_node_datatype(self, model):
        node = self.onnx_node
        dtype = model.get_tensor_datatype(node.input[0])
        model.set_tensor_datatype(node.output[0], dtype)

    def execute_node(self, context, graph):
        node = self.onnx_node
        inp_name = node.input[0]
        out_name = node.output[0]
        inp = context[inp_name]
        context[out_name] = inp

    def verify_node(self):
        pass

    def __get_stream_name(self, name: str) -> str:
        """
        Returns the name of the stream for the tensor.
        """
        return f"{name}_stream"

    def __get_variable_declaration(self, model) -> str:
        """ Get the internal cpp variables of the StreamingMemory node.
        Args:
            model (ModelWrapper): The model with quantization information.
        Returns:
            str: A string representing the declaration of internal variables.
        """
        return ""

    def __get_pad_value(self, pad_value, output_quant):
        """ Get the pad value in HLS format.
        Args:
            pad_value (float): The pad value as a float.
            output_quant: The quantization information of the output tensor.
        Returns:
            str: The pad value in HLS format.
        """
        if output_quant.signed:
            # Convert to signed representation
            if pad_value == float('-inf'):
                return f"{int(-(2 ** (output_quant.bitwidth - 1)))}"
            else:
                return str(int(pad_value))
        else:
            return str(int(pad_value) if pad_value >= 0 else int(0))
    
    def accepted_input_layout(self) -> tuple | None:
        """ StreamingLineBuffer only supports NHWC layout. """
        return (0, 2, 3, 1)
    
    def produced_output_layout(self, input_layout: tuple | None) -> tuple | None:
        """ StreamingLineBuffer only supports NHWC layout."""
        return (0, 2, 3, 1)

    def lower_to_hls(self, model: ModelWrapper, hls_tag: int):
        """
        Lower the StreamingLineBuffer node to HLS kernels.
        Args:
          model: ModelWrapper
          hls_tag: starting HLS tag integer
        Returns:
          nodes: List[onnx.NodeProto]
          initializers: List[onnx.TensorProto]
          fifo: Dict[str, TensorFifo]
        """

        hls_kernels = []
        fifos = {}
        codegen = HLSCodegen.from_model(model)
        output_type = require_tensor_type(model, self.onnx_node.output[0])
        output_layout = require_tensor_layout(model, self.onnx_node.output[0])
        output_shape = self.require_4d_output_shape(model, 0, output_layout)

        FH = self.get_nodeattr("kernel_shape")[0]
        FW = self.get_nodeattr("kernel_shape")[1]
        PAD_L = self.get_nodeattr("pads")[1]
        STRIDE_W = self.get_nodeattr("strides")[1]
        FW_EXTENDED = FW + (self.get_nodeattr("width_unroll") - 1) * STRIDE_W

        # Create output fifo streams from the pixelWindowSelector and the
        # Pad if needed.
        output_name = self.__get_stream_name(self.onnx_node.output[0])
        if self.get_nodeattr("pads") != [0, 0, 0, 0]:
            for i in range(FH * FW_EXTENDED):
                fifos[f"{output_name}_{i}_"] = TensorFifo(
                    depth=0,
                    hls_type=codegen.word_type(
                        output_type, self.get_nodeattr("out_word_array")
                    ),
                    n_array=FH * FW_EXTENDED,
                )
            output_name = f"{self.onnx_node.output[0]}_prepad_stream"

        for i in range(FH * FW_EXTENDED):
            fifos[f"{output_name}_{i}_"] = TensorFifo(
                depth=0,
                hls_type=codegen.word_type(
                    output_type, self.get_nodeattr("out_word_array")
                ),
                n_array=FH * FW_EXTENDED,
            )

        windows_dict = list(range(FH * FW_EXTENDED))
        for i_fh in range(FH):
            for i_fw in range(FW_EXTENDED):
                # The pixels are created in reverse order, starting from the right bottom corner of the window,
                # which has index 0.
                pixel_index = i_fh * FW_EXTENDED + i_fw

                # Pixel coordinates within the kernel window. The left top corner is (0,0).
                pixel_h = FH - 1 - i_fh
                pixel_w = FW_EXTENDED - 1 - i_fw

                # Determine the input stream which provides data to this pixel.
                input_stream = (
                    pixel_w + PAD_L * (self.get_nodeattr("width_unroll") - 1)
                ) % self.get_nodeattr("width_unroll")

                windows_dict[pixel_index] = {"h": pixel_h, "w": pixel_w, "stream": input_stream}

        for i_fh in range(FH):
            for i_fw in range(FW_EXTENDED):
                function_args = set()
                pixel_index = i_fh * FW_EXTENDED + i_fw
                pixel_h = FH - 1 - i_fh
                pixel_w = FW_EXTENDED - 1 - i_fw

                # Get the section of tensor considered by this pixel.
                w_stream = windows_dict[pixel_index]["stream"]

                # Determine the input stream for this pixel.
                pixel_input_name = []
                if pixel_index < self.get_nodeattr("width_unroll"):
                    # Directly from input stream.
                    pixel_input_name.append(
                        f"{self.__get_stream_name(self.onnx_node.input[0])}_{w_stream}_"
                    )
                else:
                    # From the internal buffer.
                    buffer_index = pixel_index - self.get_nodeattr("width_unroll")
                    pixel_input_name.append(f"{self.onnx_node.name}_buffer_stream_{buffer_index}_")
                function_args.add((
                    "i_data",
                    codegen.channel_type("TWord"),
                ))

                # Determine the output stream for this pixel.
                pixel_output_name = [f"{output_name}_{(FH * FW_EXTENDED) - pixel_index - 1}_"]
                function_args.add((
                    "o_data",
                    codegen.channel_type("TWord"),
                ))

                # Determine the output shift stream for this pixel.
                if pixel_index < FH * FW_EXTENDED - self.get_nodeattr("width_unroll"):
                    # Search the next pixel with the same w_stream.
                    next_pixel_index = None
                    for search_pixel_index in range(pixel_index + 1, FH * FW_EXTENDED):
                        if windows_dict[search_pixel_index]["stream"] == w_stream:
                            next_pixel_index = search_pixel_index
                            break
                    next_pixel_index_h = windows_dict[next_pixel_index]["h"]
                    next_pixel_index_w = windows_dict[next_pixel_index]["w"]

                    distance = (
                        (pixel_h - next_pixel_index_h) * output_shape[-2]
                        + (pixel_w - next_pixel_index_w)
                    ) * output_shape[-1]
                    # logger.info(f"Raw Pixel {pixel_index} ({pixel_h},{pixel_w}) shift distance to pixel {next_pixel_index} ({next_pixel_index_h},{next_pixel_index_w}): {distance}")
                    distance //= self.get_nodeattr("width_unroll") * self.get_nodeattr(
                        "channel_unroll"
                    )
                    # logger.info(f"Pixel {pixel_index} ({pixel_h},{pixel_w}) shift distance to pixel {next_pixel_index} ({next_pixel_index_h},{next_pixel_index_w}): {distance}")
                    fifos[f"{self.onnx_node.name}_buffer_stream_{pixel_index}_"] = TensorFifo(
                        depth=distance + 1,
                        hls_type=codegen.word_type(
                            output_type, self.get_nodeattr("in_word_array")
                        ),
                        n_array=FH * FW_EXTENDED - self.get_nodeattr("width_unroll"),
                    )

                    next_pixel_index = next_pixel_index - self.get_nodeattr("width_unroll")
                    pixel_output_name.append(f"{self.onnx_node.name}_buffer_stream_{next_pixel_index}_")
                    function_args.add((
                        "o_shift_data",
                        codegen.channel_type("TWord"),
                    ))

                # Create run call
                run = cpp_function(
                    name=f"{self.onnx_node.name}_pixel_{pixel_index}.run",
                    return_type="void",
                    arguments=function_args,
                )
                run_call = run.generate_call([hls_tag], *pixel_input_name, *pixel_output_name)

                # Create step call
                step = cpp_function(
                    name=f"{self.onnx_node.name}_pixel_{pixel_index}.step",
                    return_type="ActorStatus",
                    arguments=function_args,
                )
                step_call = step.generate_call(
                    [], *pixel_input_name, *pixel_output_name
                )

                # Create the WindowSelector object.
                WindowSelector = cpp_object(
                    f"StreamingWindowSelector",
                    f"{self.onnx_node.name}_pixel_{pixel_index}",
                    template_args=[
                        (
                            codegen.word_type(
                                output_type, self.get_nodeattr("in_word_array")
                            ),
                            "TWord",
                        ),
                        (output_shape[-3], "IN_HEIGHT"),
                        (output_shape[-2], "IN_WIDTH"),
                        (output_shape[-1], "IN_CH"),
                        (self.get_nodeattr("kernel_shape")[0], "FH"),
                        (self.get_nodeattr("kernel_shape")[1], "FW"),
                        (self.get_nodeattr("strides")[0], "STRIDE_H"),
                        (self.get_nodeattr("strides")[1], "STRIDE_W"),
                        (self.get_nodeattr("dilation")[0], "DILATION_H"),
                        (self.get_nodeattr("dilation")[1], "DILATION_W"),
                        (self.get_nodeattr("pads")[0], "PAD_T"),
                        (self.get_nodeattr("pads")[1], "PAD_L"),
                        (self.get_nodeattr("pads")[2], "PAD_B"),
                        (self.get_nodeattr("pads")[3], "PAD_R"),
                        (pixel_h, "POS_H"),
                        (pixel_w, "POS_W"),
                        (self.get_nodeattr("width_unroll"), "W_PAR"),
                        (self.get_nodeattr("channel_unroll"), "CH_PAR"),
                    ],
                )

                # Create the HLS kernel for this pixel.
                hls_kernels.append(
                    HLSKernel.make_node(
                        inputs=pixel_input_name,
                        outputs=pixel_output_name,
                        name=f"{self.onnx_node.name}_pixel_{pixel_index}_hls",
                        domain="nn2fpga.compiler.custom_op",
                        original_op_type="StreamingWindowSelector",
                        hls_object_name=f"{self.onnx_node.name}_pixel_{pixel_index}",
                        hls_tag=hls_tag,
                        hls_variable_declarations=self.__get_variable_declaration(
                            model
                        ),
                        hls_run_call=run_call,
                        hls_step_call=step_call if codegen.supports_step_calls else "",
                        hls_object_declaration=WindowSelector.generate_declaration(),
                    )
                )

                hls_tag += 1

        if self.get_nodeattr("pads") != [0, 0, 0, 0]:
            # Create the Pad kernel.
            input_name = f"{self.onnx_node.output[0]}_prepad_stream"
            input_names = [
                f"{self.onnx_node.output[0]}_prepad_stream_{i}_"
                for i in range(FH * FW_EXTENDED)
            ]
            output_name = f"{self.__get_stream_name(self.onnx_node.output[0])}"
            output_names = [
                f"{self.__get_stream_name(self.onnx_node.output[0])}_{i}_"
                for i in range(FH * FW_EXTENDED)
            ]
            pad_template_args = [
                (
                    codegen.word_type(
                        output_type, self.get_nodeattr("in_word_array")
                    ),
                    "TWord",
                ),
                (codegen.scalar_type(output_type), "TData"),
                (output_shape[-3], "IN_HEIGHT"),
                (output_shape[-2], "IN_WIDTH"),
                (output_shape[-1], "IN_CH"),
                (self.get_nodeattr("kernel_shape")[0], "FH"),
                (self.get_nodeattr("kernel_shape")[1], "FW"),
                (self.get_nodeattr("strides")[0], "STRIDE_H"),
                (self.get_nodeattr("strides")[1], "STRIDE_W"),
                (self.get_nodeattr("dilation")[0], "DILATION_H"),
                (self.get_nodeattr("dilation")[1], "DILATION_W"),
                (self.get_nodeattr("pads")[0], "PAD_T"),
                (self.get_nodeattr("pads")[1], "PAD_L"),
                (self.get_nodeattr("pads")[2], "PAD_B"),
                (self.get_nodeattr("pads")[3], "PAD_R"),
                (self.get_nodeattr("width_unroll"), "W_PAR"),
                (self.get_nodeattr("channel_unroll"), "CH_PAR"),
                (
                    self.__get_pad_value(
                        self.get_nodeattr("pad_value"), output_type
                    ),
                    "PAD_VALUE",
                ),
            ]
            function_args = (
                ("i_data", codegen.channel_type("TWord")),
                ("o_data", codegen.channel_type("TWord")),
            )

            if codegen.backend == "catapult":
                for pixel_index, (input_stream, output_stream) in enumerate(
                    zip(input_names, output_names)
                ):
                    pos_h, pos_w = divmod(pixel_index, FW_EXTENDED)
                    pad_name = f"{self.onnx_node.name}_pad_pixel_{pixel_index}"
                    run = cpp_function(
                        name=f"{pad_name}.run",
                        return_type="void",
                        arguments=function_args,
                    )
                    Pad = cpp_object(
                        "StreamingPad", pad_name, template_args=pad_template_args
                    )
                    hls_kernels.append(
                        HLSKernel.make_node(
                            inputs=[input_stream],
                            outputs=[output_stream],
                            name=f"{pad_name}_hls",
                            domain="nn2fpga.compiler.custom_op",
                            original_op_type="StreamingPad",
                            hls_object_name=pad_name,
                            hls_tag=hls_tag,
                            hls_variable_declarations=self.__get_variable_declaration(
                                model
                            ),
                            hls_run_call=run.generate_call(
                                [pos_h, pos_w, hls_tag], input_stream, output_stream
                            ),
                            hls_step_call="",
                            hls_object_declaration=Pad.generate_declaration(),
                        )
                    )
                    hls_tag += 1
            else:
                run = cpp_function(
                    name=f"{self.onnx_node.name}_pad.run",
                    return_type="void",
                    arguments=function_args,
                )
                run_call = run.generate_call([hls_tag], input_name, output_name)

                step = cpp_function(
                    name=f"{self.onnx_node.name}_pad.step",
                    return_type="ActorStatus",
                    arguments=function_args,
                )
                step_call = step.generate_call([], input_name, output_name)

                Pad = cpp_object(
                    "StreamingPad",
                    f"{self.onnx_node.name}_pad",
                    template_args=pad_template_args,
                )

                hls_kernels.append(
                    HLSKernel.make_node(
                        inputs=input_names,
                        outputs=output_names,
                        name=f"{self.onnx_node.name}_pad_hls",
                        domain="nn2fpga.compiler.custom_op",
                        original_op_type="StreamingPad",
                        hls_object_name=f"{self.onnx_node.name}_pad",
                        hls_tag=hls_tag,
                        hls_variable_declarations=self.__get_variable_declaration(model),
                        hls_run_call=run_call,
                        hls_step_call=step_call,
                        hls_object_declaration=Pad.generate_declaration(),
                    )
                )
                hls_tag += 1

        return hls_kernels, [], fifos, hls_tag

    def get_latency(self, model: ModelWrapper) -> int:
        """ Estimate the latency of the StreamingLineBuffer.
        Args:
            model (ModelWrapper): The model with quantization information.
        Returns:
            int: Estimated latency in clock cycles.
        """
        output_shape = self.require_4d_output_shape(model, 0)

        # Retrieve current parallelization attributes if not provided.
        unroll_factor = np.prod([
            self.get_nodeattr("channel_unroll"),
            self.get_nodeattr("width_unroll"),
        ])

        return np.prod(output_shape) // unroll_factor

    def get_brams(self, model: ModelWrapper) -> int:
        """ Estimate the BRAM usage of the StreamingLineBuffer.

        Args:
            model (ModelWrapper): The model with quantization information.

        Returns:
            int: Estimated BRAM usage.
        """
        return 0

    def get_dsps(self, model: ModelWrapper) -> int:
        """ Estimate the DSP usage of the StreamingLineBuffer.

        Args:
            model (ModelWrapper): The model with quantization information.

        Returns:
            int: Estimated DSP usage.
        """
        return 0

    def has_linebuffer(self) -> bool:
        """ Check if the StreamingLineBuffer operation requires a line buffer.
        Returns:
            bool: True if a line buffer is required, False otherwise.
        """
        return False
