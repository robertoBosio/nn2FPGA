from onnx import TensorProto, helper
from qonnx.util.basic import get_by_name
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.custom_op.registry import getCustomOp
from qonnx.util.basic import qonnx_make_model

import nn2fpga.compiler.custom_op  # noqa: F401
from nn2fpga.compiler.core.acceleratorpackage import AcceleratorPackage
from nn2fpga.compiler.core.tensor_layout import TensorLayout, set_custom_tensor_layout
from nn2fpga.compiler.core.tensor_fifo import set_custom_tensor_fifo_metadata
from nn2fpga.compiler.core.tensor_type import (
    QuantizedTensorType,
    get_custom_tensor_datatype,
    set_custom_tensor_datatype,
)
from nn2fpga.compiler.transforms.insert_streaming_line_buffer import InsertStreamingLineBuffer
from nn2fpga.compiler.transforms.embed_hls_code import generate_hls_code


def _build_streaming_conv_model(*, asym_folding: int, zeropt: int) -> ModelWrapper:
    graph_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 4, 4])

    conv_node = helper.make_node(
        "StreamingConv",
        inputs=[
            "input",
            "weights",
            "weight_scale",
            "weight_zero_point",
            "weight_bitwidth",
            "bias",
            "bias_scale",
            "bias_zero_point",
            "bias_bitwidth",
        ],
        outputs=["output"],
        name="conv0",
        domain="nn2fpga.compiler.custom_op",
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        strides=[2, 2],
        dilations=[1, 1],
        group=1,
        asym_folding=asym_folding,
        w_signed=1,
        b_signed=1,
    )

    graph = helper.make_graph(
        [conv_node],
        "insert_streaming_line_buffer_graph",
        [graph_input],
        [graph_output],
        initializer=[
            helper.make_tensor("weights", TensorProto.FLOAT, [4, 3, 3, 3], [1.0] * (4 * 3 * 3 * 3)),
            helper.make_tensor("weight_scale", TensorProto.FLOAT, [1], [0.25]),
            helper.make_tensor("weight_zero_point", TensorProto.INT8, [1], [0]),
            helper.make_tensor("weight_bitwidth", TensorProto.INT32, [1], [8]),
            helper.make_tensor("bias", TensorProto.FLOAT, [4], [0.0, 0.0, 0.0, 0.0]),
            helper.make_tensor("bias_scale", TensorProto.FLOAT, [1], [0.125]),
            helper.make_tensor("bias_zero_point", TensorProto.INT32, [1], [0]),
            helper.make_tensor("bias_bitwidth", TensorProto.INT32, [1], [32]),
        ],
    )

    model = ModelWrapper(qonnx_make_model(graph, producer_name="test_insert_streaming_line_buffer"))
    set_custom_tensor_datatype(
        model,
        "input",
        QuantizedTensorType(
            bitwidth=8,
            signed=1,
            scale=0.5,
            zeropt=zeropt,
            narrow=0,
            rounding_mode="ROUND",
        ),
    )
    return model


def test_insert_streaming_line_buffer_uses_folded_input_zero_point_as_padding():
    model = _build_streaming_conv_model(asym_folding=1, zeropt=3)

    transformed_model, changed = InsertStreamingLineBuffer().apply(model)

    assert changed is False
    linebuffer_node = transformed_model.get_nodes_by_op_type("StreamingCircularLineBuffer")[0]
    assert linebuffer_node.name == "conv0_streaming_linebuffer"
    assert get_by_name(linebuffer_node.attribute, "pad_value").f == 3.0


def test_insert_streaming_line_buffer_keeps_zero_padding_without_folding():
    model = _build_streaming_conv_model(asym_folding=0, zeropt=3)

    transformed_model, changed = InsertStreamingLineBuffer().apply(model)

    assert changed is False
    linebuffer_node = transformed_model.get_nodes_by_op_type("StreamingCircularLineBuffer")[0]
    assert linebuffer_node.name == "conv0_streaming_linebuffer"
    assert get_by_name(linebuffer_node.attribute, "pad_value").f == 0.0


def test_insert_streaming_line_buffer_uses_selector_network_for_catapult():
    model = _build_streaming_conv_model(asym_folding=0, zeropt=3)
    model.set_metadata_prop("hls_backend", "catapult")

    transformed_model, changed = InsertStreamingLineBuffer().apply(model)

    assert changed is False
    linebuffer_node = transformed_model.get_nodes_by_op_type("StreamingLineBuffer")[0]
    assert linebuffer_node.name == "conv0_streaming_linebuffer"


def test_catapult_selector_lowering_uses_ac_channels_without_step_calls():
    model = _build_streaming_conv_model(asym_folding=0, zeropt=3)
    model.set_metadata_prop("hls_backend", "catapult")
    transformed_model, _ = InsertStreamingLineBuffer().apply(model)

    linebuffer = getCustomOp(
        transformed_model.get_nodes_by_op_type("StreamingLineBuffer")[0]
    )
    set_custom_tensor_datatype(
        transformed_model,
        "conv0_window",
        get_custom_tensor_datatype(transformed_model, "input"),
    )
    set_custom_tensor_layout(
        transformed_model, "conv0_window", TensorLayout.identity(4)
    )
    hls_nodes, _, fifo_metadata, _ = linebuffer.lower_to_hls(transformed_model, 0)
    selector_nodes = [
        getCustomOp(node)
        for node in hls_nodes
        if getCustomOp(node).get_nodeattr("original_op_type")
        == "StreamingWindowSelector"
    ]
    pad_nodes = [
        getCustomOp(node)
        for node in hls_nodes
        if getCustomOp(node).get_nodeattr("original_op_type") == "StreamingPad"
    ]

    assert len(selector_nodes) == 9
    assert len(pad_nodes) == 9
    assert all("ac_int<8, true>" in fifo.hls_type for fifo in fifo_metadata.values())
    for selector in selector_nodes:
        assert selector.get_nodeattr("hls_step_call") == ""
        assert "std::array<ac_int<8, true>, 1>" in selector.get_nodeattr(
            "hls_object_declaration"
        )
    for pixel_index, pad in enumerate(pad_nodes):
        pos_h, pos_w = divmod(pixel_index, 3)
        assert len(pad.onnx_node.input) == 1
        assert len(pad.onnx_node.output) == 1
        assert pad.get_nodeattr("hls_step_call") == ""
        assert f".run<{pos_h}, {pos_w}," in pad.get_nodeattr("hls_run_call")


def test_catapult_linebuffer_generates_independent_pad_actor_source():
    model = _build_streaming_conv_model(asym_folding=0, zeropt=3)
    model.set_metadata_prop("hls_backend", "catapult")
    transformed_model, _ = InsertStreamingLineBuffer().apply(model)
    set_custom_tensor_datatype(
        transformed_model,
        "conv0_window",
        get_custom_tensor_datatype(transformed_model, "input"),
    )
    set_custom_tensor_layout(
        transformed_model, "conv0_window", TensorLayout.identity(4)
    )
    linebuffer = getCustomOp(
        transformed_model.get_nodes_by_op_type("StreamingLineBuffer")[0]
    )
    hls_nodes, _, fifo_metadata, _ = linebuffer.lower_to_hls(transformed_model, 0)

    hls_model = ModelWrapper(
        qonnx_make_model(helper.make_graph(hls_nodes, "catapult_linebuffer", [], []))
    )
    hls_model.set_metadata_prop("hls_backend", "catapult")
    hls_model.set_metadata_prop("use_dma", "true")
    hls_model.set_metadata_prop("top_name", "catapult_linebuffer")
    for name, fifo in fifo_metadata.items():
        hls_model.graph.value_info.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])
        )
        set_custom_tensor_fifo_metadata(hls_model, name, fifo)

    code = generate_hls_code(hls_model, AcceleratorPackage())

    assert "hls::stream" not in code
    assert "#pragma HLS" not in code
    for pixel_index in range(9):
        pos_h, pos_w = divmod(pixel_index, 3)
        assert (
            f"conv0_streaming_linebuffer_pad_pixel_{pixel_index}.run<"
            f"{pos_h}, {pos_w}," in code
        )
