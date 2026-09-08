#include "npu_tvm_runtime.h"
#include "npu_direct_panel.h"

#include <limits.h>
#include <string.h>

typedef struct {
    size_t region_offset[NPU_TVM_RUNTIME_REGION_COUNT];
    size_t total_bytes;
} npu_tvm_arena_layout_t;

static npu_tvm_runtime_platform_t npu_tvm_platform;
static int npu_tvm_platform_registered;

static int npu_tvm_size_add(size_t left, size_t right, size_t *result)
{
    if (result == (size_t *)0 || right > SIZE_MAX - left) {
        return NPU_DRV_ERANGE;
    }
    *result = left + right;
    return NPU_DRV_OK;
}

static int npu_tvm_size_align(size_t value,
                              size_t alignment,
                              size_t *result)
{
    size_t remainder;

    if (result == (size_t *)0 ||
        alignment == 0u ||
        (alignment & (alignment - 1u)) != 0u) {
        return NPU_DRV_EINVAL;
    }
    remainder = value & (alignment - 1u);
    if (remainder == 0u) {
        *result = value;
        return NPU_DRV_OK;
    }
    return npu_tvm_size_add(value, alignment - remainder, result);
}

static int npu_tvm_dtype_bits(uint8_t dtype, uint8_t *bits)
{
    if (bits == (uint8_t *)0) {
        return NPU_DRV_EINVAL;
    }
    switch (dtype) {
    case NPU_DRV_DTYPE_INT4:
        *bits = 4u;
        return NPU_DRV_OK;
    case NPU_DRV_DTYPE_INT8:
        *bits = 8u;
        return NPU_DRV_OK;
    case NPU_DRV_DTYPE_INT16:
        *bits = 16u;
        return NPU_DRV_OK;
    case NPU_DRV_DTYPE_INT32:
        *bits = 32u;
        return NPU_DRV_OK;
    default:
        return NPU_DRV_EINVAL;
    }
}

static int npu_tvm_binding_elements(
    const npu_tvm_runtime_binding_t *binding,
    uint64_t *elements)
{
    uint64_t count = 1u;
    uint8_t index;

    if (binding == (const npu_tvm_runtime_binding_t *)0 ||
        elements == (uint64_t *)0 ||
        binding->name == (const char *)0 ||
        binding->base_select == 0u ||
        binding->base_select >= NPU_TVM_RUNTIME_REGION_COUNT ||
        binding->rank == 0u ||
        binding->rank > NPU_TVM_RUNTIME_MAX_RANK ||
        binding->reserved != 0u) {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < binding->rank; index++) {
        uint32_t dimension = binding->shape[index];
        if (dimension == 0u ||
            count > UINT64_MAX / (uint64_t)dimension) {
            return NPU_DRV_ERANGE;
        }
        count *= dimension;
    }
    for (; index < NPU_TVM_RUNTIME_MAX_RANK; index++) {
        if (binding->shape[index] != 0u) {
            return NPU_DRV_EINVAL;
        }
    }
    *elements = count;
    return NPU_DRV_OK;
}

static int npu_tvm_binding_validate(
    const npu_tvm_runtime_model_t *model,
    const npu_tvm_runtime_binding_t *binding)
{
    uint64_t elements;
    uint64_t storage_bits;
    uint64_t storage_bytes;
    uint64_t row_count;
    uint64_t row_bytes;
    uint64_t end;
    uint8_t bits;
    int result;

    result = npu_tvm_binding_elements(binding, &elements);
    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_tvm_dtype_bits(binding->dtype, &bits);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (bits == 4u) {
        uint32_t final_dimension =
            binding->shape[binding->rank - 1u];
        row_count = elements / final_dimension;
        row_bytes = ((uint64_t)final_dimension + 1u) / 2u;
        if (row_count > UINT64_MAX / row_bytes) {
            return NPU_DRV_ERANGE;
        }
        storage_bytes = row_count * row_bytes;
    } else {
        if (elements > (UINT64_MAX - 7u) / bits) {
            return NPU_DRV_ERANGE;
        }
        storage_bits = elements * bits;
        storage_bytes = (storage_bits + 7u) / 8u;
    }
    if (storage_bytes != binding->bytes) {
        return NPU_DRV_EINVAL;
    }
    end = (uint64_t)binding->region_offset + binding->bytes;
    if (end > model->region_bytes[binding->base_select]) {
        return NPU_DRV_ERANGE;
    }
    return NPU_DRV_OK;
}

static int npu_tvm_tensor_validate(
    const DLTensor *tensor,
    const npu_tvm_runtime_binding_t *binding,
    uint8_t **data)
{
    uint64_t expected_elements;
    uint64_t actual_elements = 1u;
    int64_t expected_stride = 1;
    uintptr_t base;
    uint8_t bits;
    int32_t index;
    int result;

    if (tensor == (const DLTensor *)0 ||
        binding == (const npu_tvm_runtime_binding_t *)0 ||
        data == (uint8_t **)0 ||
        tensor->data == (void *)0 ||
        tensor->device.device_type != kDLCPU ||
        tensor->device.device_id != 0 ||
        tensor->ndim <= 0 ||
        tensor->ndim > (int32_t)NPU_TVM_RUNTIME_MAX_RANK ||
        tensor->ndim != (int32_t)binding->rank ||
        tensor->shape == (int64_t *)0 ||
        tensor->dtype.code != kDLInt ||
        tensor->dtype.lanes != 1u) {
        return NPU_DRV_EINVAL;
    }
    result = npu_tvm_dtype_bits(binding->dtype, &bits);
    if (result != NPU_DRV_OK || tensor->dtype.bits != bits) {
        return NPU_DRV_EINVAL;
    }
    result = npu_tvm_binding_elements(binding, &expected_elements);
    if (result != NPU_DRV_OK) {
        return result;
    }
    for (index = tensor->ndim - 1; index >= 0; index--) {
        uint64_t dimension;

        if (tensor->shape[index] <= 0) {
            return NPU_DRV_EINVAL;
        }
        if ((uint64_t)tensor->shape[index] !=
            (uint64_t)binding->shape[index]) {
            return NPU_DRV_EINVAL;
        }
        dimension = (uint64_t)tensor->shape[index];
        if (tensor->strides != (int64_t *)0 &&
            tensor->strides[index] != expected_stride) {
            return NPU_DRV_EINVAL;
        }
        if (actual_elements > UINT64_MAX / dimension ||
            expected_stride > INT64_MAX / tensor->shape[index]) {
            return NPU_DRV_ERANGE;
        }
        actual_elements *= dimension;
        expected_stride *= tensor->shape[index];
    }
    if (actual_elements != expected_elements) {
        return NPU_DRV_EINVAL;
    }
    if (bits >= 8u &&
        (tensor->byte_offset % (uint64_t)(bits / 8u)) != 0u) {
        return NPU_DRV_EINVAL;
    }
    base = (uintptr_t)tensor->data;
    if (tensor->byte_offset > UINTPTR_MAX - base) {
        return NPU_DRV_ERANGE;
    }
    *data = (uint8_t *)(base + (uintptr_t)tensor->byte_offset);
    return NPU_DRV_OK;
}

static int npu_tvm_direct_panel_validate(
    const npu_tvm_runtime_model_t *model,
    const npu_tvm_runtime_direct_panel_t *panel)
{
    npu_direct_panel_shape_t shape;
    uint64_t source_end;
    uint64_t destination_end;
    uint64_t packed_a_end;
    uint64_t packed_c_end;
    size_t element_bytes;
    size_t output_element_bytes;
    npu_drv_dtype_t output_dtype;

    if (model == (const npu_tvm_runtime_model_t *)0 ||
        panel == (const npu_tvm_runtime_direct_panel_t *)0 ||
        panel->compact_a > 1u || panel->b_int4 > 1u ||
        panel->source_base_select != NPU_TVM_RUNTIME_INPUT_REGION ||
        panel->destination_base_select != NPU_TVM_RUNTIME_OUTPUT_REGION ||
        panel->packed_a_base_select == 0u ||
        panel->packed_a_base_select >= NPU_TVM_RUNTIME_REGION_COUNT ||
        panel->packed_c_base_select == 0u ||
        panel->packed_c_base_select >= NPU_TVM_RUNTIME_REGION_COUNT) {
        return NPU_DRV_EINVAL;
    }
    shape.m = panel->m;
    shape.n = panel->n;
    shape.k = panel->k;
    shape.dtype = (npu_drv_dtype_t)panel->dtype;
    shape.b_int4 = panel->b_int4;
    if (npu_direct_panel_validate(&shape) != NPU_DRV_OK) {
        return NPU_DRV_EINVAL;
    }
    output_dtype = panel->output_dtype == 0u
        ? NPU_DRV_DTYPE_INT32
        : (npu_drv_dtype_t)panel->output_dtype;
    if (output_dtype == NPU_DRV_DTYPE_INT8) {
        output_element_bytes = 1u;
    } else if (output_dtype == NPU_DRV_DTYPE_INT16) {
        output_element_bytes = 2u;
    } else if (output_dtype == NPU_DRV_DTYPE_INT32) {
        output_element_bytes = 4u;
    } else {
        return NPU_DRV_EINVAL;
    }
    element_bytes = shape.dtype == NPU_DRV_DTYPE_INT8 ? 1u : 2u;
    if ((shape.dtype == NPU_DRV_DTYPE_INT4
             ? (uint64_t)shape.m * (((uint64_t)shape.k + 1u) / 2u)
             : (uint64_t)shape.m * shape.k * element_bytes) !=
            panel->source_bytes ||
        (uint64_t)shape.m * shape.n * output_element_bytes !=
            panel->destination_bytes ||
        (panel->compact_a != 0u
             ? npu_direct_panel_compact_a_bytes(&shape)
             : npu_direct_panel_a_bytes(&shape)) != panel->packed_a_bytes ||
        npu_direct_panel_c_bytes(&shape) != panel->packed_c_bytes) {
        return NPU_DRV_EINVAL;
    }
    source_end = (uint64_t)panel->source_region_offset +
        panel->source_bytes;
    destination_end = (uint64_t)panel->destination_region_offset +
        panel->destination_bytes;
    packed_a_end = (uint64_t)panel->packed_a_region_offset +
        panel->packed_a_bytes;
    packed_c_end = (uint64_t)panel->packed_c_region_offset +
        panel->packed_c_bytes;
    if (source_end > model->region_bytes[panel->source_base_select] ||
        destination_end > model->region_bytes[panel->destination_base_select] ||
        packed_a_end > model->region_bytes[panel->packed_a_base_select] ||
        packed_c_end > model->region_bytes[panel->packed_c_base_select]) {
        return NPU_DRV_ERANGE;
    }
    return NPU_DRV_OK;
}

static int npu_tvm_output_has_direct_restore(
    const npu_tvm_runtime_model_t *model,
    const npu_tvm_runtime_binding_t *binding)
{
    uint32_t index;

    for (index = 0u; index < model->direct_panel_count; index++) {
        const npu_tvm_runtime_direct_panel_t *panel =
            &model->direct_panels[index];
        if (binding->base_select == panel->destination_base_select &&
            binding->region_offset == panel->destination_region_offset &&
            binding->bytes == panel->destination_bytes) {
            return 1;
        }
    }
    return 0;
}

static int npu_tvm_model_validate(
    const npu_tvm_runtime_model_t *model)
{
    uint32_t expected_command_offset = 0u;
    uint32_t expected_id_offset = 0u;
    uint32_t arithmetic_group_count;
    uint32_t index;

    if (model == (const npu_tvm_runtime_model_t *)0) {
        return NPU_DRV_EINVAL;
    }
    if (model->abi_version != NPU_TVM_RUNTIME_ABI_VERSION) {
        return NPU_DRV_ENOTSUP;
    }
    arithmetic_group_count =
        ((uint32_t)model->base_mul_rows / 4u) *
        ((uint32_t)model->base_mul_cols / 4u);
    if (model->model_name == (const char *)0 ||
        model->command_bytes == (const uint8_t *)0 ||
        model->command_count == 0u ||
        model->command_ids == (const uint16_t *)0 ||
        model->command_id_count != model->command_count ||
        model->batches == (const npu_tvm_runtime_batch_t *)0 ||
        model->batch_count == 0u ||
        model->input_count == 0u ||
        model->inputs == (const npu_tvm_runtime_binding_t *)0 ||
        model->output_count == 0u ||
        model->outputs == (const npu_tvm_runtime_binding_t *)0 ||
        (model->direct_panel_count != 0u &&
         model->direct_panels == (const npu_tvm_runtime_direct_panel_t *)0) ||
        model->input_count > (uint32_t)INT32_MAX ||
        model->output_count > (uint32_t)INT32_MAX ||
        model->weight_base_select != NPU_TVM_RUNTIME_WEIGHT_REGION ||
        (model->weight_bytes != 0u &&
         model->weights == (const uint8_t *)0) ||
        model->reserved0[0] != 0u ||
        model->reserved0[1] != 0u ||
        model->reserved0[2] != 0u ||
        model->reserved1 != 0u ||
        model->region_bytes[0] != 0u ||
        model->ddr_region_capacity_bytes == 0u ||
        model->ddr_region_capacity_bytes >
            NPU_DRV_GADDR_REGION_OFFSET_BYTES ||
        model->l1_bytes < 8u ||
        model->l1_bytes > (NPU_DRV_L1_ADDR_MASK + 1u) ||
        (model->l1_bytes & 7u) != 0u ||
        (model->l1_base & 7u) != 0u ||
        model->l1_base >= model->l1_bytes ||
        model->l1_banks == 0u ||
        (model->l1_banks & (model->l1_banks - 1u)) != 0u ||
        ((model->l1_bytes / 8u) % model->l1_banks) != 0u ||
        model->task_entries == 0u ||
        model->task_entries > 32u ||
        model->mt == 0u ||
        model->kt != 16u ||
        model->nt != 8u ||
        model->base_mul_rows == 0u ||
        (model->base_mul_rows & 3u) != 0u ||
        model->base_mul_cols == 0u ||
        (model->base_mul_cols & 3u) != 0u ||
        arithmetic_group_count < 4u ||
        arithmetic_group_count > 16u ||
        (arithmetic_group_count &
         (arithmetic_group_count - 1u)) != 0u) {
        return NPU_DRV_EINVAL;
    }
#if SIZE_MAX < UINT64_MAX
    if ((uint64_t)model->command_count >
        (uint64_t)SIZE_MAX / NPU_DRV_CMD128_BYTES) {
        return NPU_DRV_ERANGE;
    }
#endif
    for (index = 1u; index < NPU_TVM_RUNTIME_REGION_COUNT; index++) {
        if (model->region_bytes[index] >
            model->ddr_region_capacity_bytes) {
            return NPU_DRV_ERANGE;
        }
    }
    if ((uint64_t)model->weight_region_offset + model->weight_bytes >
        model->region_bytes[model->weight_base_select]) {
        return NPU_DRV_ERANGE;
    }

    for (index = 0u; index < model->input_count; index++) {
        if (model->inputs[index].base_select !=
            NPU_TVM_RUNTIME_INPUT_REGION) {
            return NPU_DRV_EINVAL;
        }
        int result = npu_tvm_binding_validate(model, &model->inputs[index]);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    for (index = 0u; index < model->output_count; index++) {
        if (model->outputs[index].base_select !=
            NPU_TVM_RUNTIME_OUTPUT_REGION) {
            return NPU_DRV_EINVAL;
        }
        int result = npu_tvm_binding_validate(model, &model->outputs[index]);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    for (index = 0u; index < model->direct_panel_count; index++) {
        int result = npu_tvm_direct_panel_validate(
            model, &model->direct_panels[index]);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }

    for (index = 0u; index < model->batch_count; index++) {
        const npu_tvm_runtime_batch_t *batch = &model->batches[index];
        uint32_t command_index;

        if (batch->command_count == 0u ||
            batch->command_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
            batch->command_count > model->task_entries ||
            batch->command_offset != expected_command_offset ||
            batch->command_id_offset != expected_id_offset ||
            batch->host_sync_before > 1u ||
            batch->host_sync_after > 1u ||
            batch->contains_event_rearm > 1u ||
            batch->reserved != 0u ||
            batch->command_count >
                model->command_count - expected_command_offset ||
            batch->command_count >
                model->command_id_count - expected_id_offset) {
            return NPU_DRV_EINVAL;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            npu_drv_cmd128_t command;
            npu_drv_cmd_fields_t fields;
            uint32_t command_offset =
                batch->command_offset + command_index;
            uint32_t id_offset =
                batch->command_id_offset + command_index;
            uint32_t previous;

            memcpy(
                &command,
                model->command_bytes +
                    (size_t)command_offset * NPU_DRV_CMD128_BYTES,
                sizeof(command));
            if (npu_drv_cmd128_decode(&command, &fields) != NPU_DRV_OK ||
                model->command_ids[id_offset] >
                    NPU_DRV_MAX_COMMAND_ID ||
                fields.command_id != model->command_ids[id_offset]) {
                return NPU_DRV_EINVAL;
            }
            for (previous = 0u;
                 previous < command_index;
                 previous++) {
                if (model->command_ids[
                        batch->command_id_offset + previous] ==
                    fields.command_id) {
                    return NPU_DRV_EINVAL;
                }
            }
        }
        expected_command_offset += batch->command_count;
        expected_id_offset += batch->command_count;
    }
    if (expected_command_offset != model->command_count ||
        expected_id_offset != model->command_id_count) {
        return NPU_DRV_EINVAL;
    }
    return NPU_DRV_OK;
}

static int npu_tvm_arena_layout(
    const npu_tvm_runtime_model_t *model,
    npu_tvm_arena_layout_t *layout)
{
    size_t cursor = 0u;
    uint32_t selector;

    if (model == (const npu_tvm_runtime_model_t *)0 ||
        layout == (npu_tvm_arena_layout_t *)0) {
        return NPU_DRV_EINVAL;
    }
    memset(layout, 0, sizeof(*layout));
    for (selector = 1u;
         selector < NPU_TVM_RUNTIME_REGION_COUNT;
         selector++) {
        size_t span = model->region_bytes[selector];
        int result = npu_tvm_size_align(
            cursor,
            NPU_TVM_RUNTIME_ARENA_ALIGNMENT,
            &cursor);
        if (result != NPU_DRV_OK) {
            return result;
        }
        layout->region_offset[selector] = cursor;
        if (span == 0u) {
            span = 1u;
        }
        result = npu_tvm_size_align(
            span,
            NPU_TVM_RUNTIME_ARENA_ALIGNMENT,
            &span);
        if (result != NPU_DRV_OK ||
            npu_tvm_size_add(cursor, span, &cursor) != NPU_DRV_OK) {
            return NPU_DRV_ERANGE;
        }
    }
    layout->total_bytes = cursor;
    return NPU_DRV_OK;
}

static int npu_tvm_clear_device_addresses(npu_driver_t *driver)
{
    static const uint32_t base_registers[] = {
        NPU_DRV_REG_INPUT_BASE,
        NPU_DRV_REG_WEIGHT_BASE,
        NPU_DRV_REG_WORK_BASE,
        NPU_DRV_REG_OUTPUT_BASE,
        NPU_DRV_REG_KV_BASE
    };
    size_t index;
    int result = NPU_DRV_OK;

    if (npu_drv_set_base(
            driver, NPU_DRV_REG_M_AXI_ADDR_BASE, 0u) != NPU_DRV_OK) {
        result = NPU_DRV_EIO;
    }
    for (index = 0u;
         index < sizeof(base_registers) / sizeof(base_registers[0]);
         index++) {
        if (npu_drv_set_base(
                driver, base_registers[index], 0u) != NPU_DRV_OK) {
            result = NPU_DRV_EIO;
        }
    }
    if (npu_drv_set_base(
            driver, NPU_DRV_REG_M_AXI_ADDR_LIMIT, 0u) != NPU_DRV_OK) {
        result = NPU_DRV_EIO;
    }
    return result;
}

static int npu_tvm_prepare_direct_panels(
    const npu_tvm_runtime_model_t *model,
    const npu_tvm_arena_layout_t *layout,
    npu_tvm_dma_arena_t *arena)
{
    uint32_t index;

    for (index = 0u; index < model->direct_panel_count; index++) {
        const npu_tvm_runtime_direct_panel_t *panel =
            &model->direct_panels[index];
        npu_direct_panel_shape_t shape;
        uint8_t *source;
        uint8_t *packed_a;
        size_t source_stride;
        size_t element_bytes;
        int result;

        shape.m = panel->m;
        shape.n = panel->n;
        shape.k = panel->k;
        shape.dtype = (npu_drv_dtype_t)panel->dtype;
        shape.b_int4 = panel->b_int4;
        if (panel->compact_a != 0u &&
            panel->packed_a_base_select == panel->source_base_select &&
            panel->packed_a_region_offset == panel->source_region_offset &&
            panel->packed_a_bytes == panel->source_bytes) {
            continue;
        }
        element_bytes = shape.dtype == NPU_DRV_DTYPE_INT8 ? 1u : 2u;
        source_stride = shape.dtype == NPU_DRV_DTYPE_INT4
            ? ((size_t)shape.k + 1u) / 2u
            : (size_t)shape.k * element_bytes;
        source = (uint8_t *)arena->cpu_address +
            layout->region_offset[panel->source_base_select] +
            panel->source_region_offset;
        packed_a = (uint8_t *)arena->cpu_address +
            layout->region_offset[panel->packed_a_base_select] +
            panel->packed_a_region_offset;
        result = panel->compact_a != 0u
            ? npu_direct_panel_pack_compact_a(
                packed_a,
                panel->packed_a_bytes,
                source,
                panel->source_bytes,
                source_stride,
                &shape)
            : npu_direct_panel_pack_a(
                packed_a,
                panel->packed_a_bytes,
                source,
                panel->source_bytes,
                source_stride,
                &shape);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    return NPU_DRV_OK;
}

static int npu_tvm_restore_direct_panels(
    const npu_tvm_runtime_platform_t *platform,
    const npu_tvm_runtime_model_t *model,
    const npu_tvm_arena_layout_t *layout,
    npu_tvm_dma_arena_t *arena)
{
    uint32_t index;

    for (index = 0u; index < model->direct_panel_count; index++) {
        const npu_tvm_runtime_direct_panel_t *panel =
            &model->direct_panels[index];
        npu_direct_panel_shape_t shape;
        npu_drv_dtype_t output_dtype;
        size_t output_element_bytes;
        uint8_t *packed_c;
        uint8_t *destination;
        int result;

        shape.m = panel->m;
        shape.n = panel->n;
        shape.k = panel->k;
        shape.dtype = (npu_drv_dtype_t)panel->dtype;
        shape.b_int4 = panel->b_int4;
        output_dtype = panel->output_dtype == 0u
            ? NPU_DRV_DTYPE_INT32
            : (npu_drv_dtype_t)panel->output_dtype;
        output_element_bytes = output_dtype == NPU_DRV_DTYPE_INT8
            ? 1u : output_dtype == NPU_DRV_DTYPE_INT16 ? 2u : 4u;
        packed_c = (uint8_t *)arena->cpu_address +
            layout->region_offset[panel->packed_c_base_select] +
            panel->packed_c_region_offset;
        destination = (uint8_t *)arena->cpu_address +
            layout->region_offset[panel->destination_base_select] +
            panel->destination_region_offset;
        result = npu_drv_sync_for_cpu(
            platform->driver, packed_c, panel->packed_c_bytes);
        if (result != NPU_DRV_OK) {
            return result;
        }
        result = npu_direct_panel_unpack_c(
            destination,
            panel->destination_bytes,
            (size_t)shape.n * output_element_bytes,
            packed_c,
            panel->packed_c_bytes,
            output_dtype,
            &shape);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    return NPU_DRV_OK;
}

static int npu_tvm_submit_commands(
    const npu_tvm_runtime_platform_t *platform,
    const npu_tvm_runtime_model_t *model,
    uint32_t command_offset,
    uint32_t command_count)
{
    npu_drv_cmd128_t commands[
        NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_result_t results[
        NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS];
    npu_drv_submit_batch_result_t summary;
    uint32_t command_index;

    if (command_count == 0u ||
        command_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS ||
        command_count > model->command_count ||
        command_offset > model->command_count - command_count) {
        return NPU_DRV_EINVAL;
    }
    for (command_index = 0u;
         command_index < command_count;
         command_index++) {
        size_t byte_offset =
            (size_t)(command_offset + command_index) *
            NPU_DRV_CMD128_BYTES;
        memcpy(
            &commands[command_index],
            model->command_bytes + byte_offset,
            sizeof(commands[command_index]));
    }
    return npu_drv_submit_batch(
        platform->driver,
        commands,
        command_count,
        results,
        &summary);
}

static int npu_tvm_submit_command_range(
    const npu_tvm_runtime_platform_t *platform,
    const npu_tvm_runtime_model_t *model,
    uint32_t command_offset,
    uint32_t command_count)
{
    while (command_count != 0u) {
        uint32_t burst_count = command_count;
        int result;

        if (burst_count > NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS) {
            burst_count = NPU_DRV_CMD_FIFO_MAX_BURST_COMMANDS;
        }
        result = npu_tvm_submit_commands(
            platform, model, command_offset, burst_count);
        if (result != NPU_DRV_OK) {
            return result;
        }
        command_offset += burst_count;
        command_count -= burst_count;
    }
    return NPU_DRV_OK;
}

static int npu_tvm_wait_and_ack(
    const npu_tvm_runtime_platform_t *platform,
    uint16_t command_id)
{
    npu_drv_task_status_t status;
    uint32_t poll_limit =
        platform->task_poll_limit == 0u
            ? NPU_TVM_RUNTIME_DEFAULT_POLL_LIMIT
            : platform->task_poll_limit;
    int result = npu_drv_wait_task(
        platform->driver,
        command_id,
        poll_limit,
        &status);

    if (result != NPU_DRV_OK) {
        return result;
    }
    result = npu_drv_ack_task_wait(
        platform->driver, command_id, poll_limit);
    if (result != NPU_DRV_OK) {
        return result;
    }
    return status.status == 0u ? NPU_DRV_OK : NPU_DRV_EDEVICE;
}

static int npu_tvm_execute_synchronized_batches(
    const npu_tvm_runtime_platform_t *platform,
    const npu_tvm_runtime_model_t *model)
{
    uint32_t batch_index;

    for (batch_index = 0u;
         batch_index < model->batch_count;
         batch_index++) {
        const npu_tvm_runtime_batch_t *batch =
            &model->batches[batch_index];
        uint32_t command_index;
        int result = npu_tvm_submit_commands(
            platform,
            model,
            batch->command_offset,
            batch->command_count);
        if (result != NPU_DRV_OK) {
            return result;
        }
        for (command_index = 0u;
             command_index < batch->command_count;
             command_index++) {
            uint16_t command_id = model->command_ids[
                batch->command_id_offset + command_index];

            result = npu_tvm_wait_and_ack(platform, command_id);
            if (result != NPU_DRV_OK) {
                return result;
            }
        }
    }
    return NPU_DRV_OK;
}

static int npu_tvm_execute(
    const npu_tvm_runtime_platform_t *platform,
    const npu_tvm_runtime_model_t *model)
{
    uint32_t command_index;
    uint32_t next_command;
    uint32_t initial_count;
    uint32_t batch_index;
    int requires_synchronized_batches = 0;
    int result;

    for (batch_index = 0u;
         batch_index < model->batch_count;
         batch_index++) {
        if (model->batches[batch_index].contains_event_rearm != 0u) {
            requires_synchronized_batches = 1;
            break;
        }
        if (batch_index + 1u < model->batch_count &&
            (model->batches[batch_index].host_sync_after != 0u ||
             model->batches[batch_index + 1u].host_sync_before != 0u)) {
            requires_synchronized_batches = 1;
            break;
        }
    }
    if (requires_synchronized_batches != 0) {
        result = npu_tvm_execute_synchronized_batches(platform, model);
        if (result != NPU_DRV_OK) {
            return result;
        }
    } else {
        initial_count = model->command_count;
        if (initial_count > model->task_entries) {
            initial_count = model->task_entries;
        }
        result = npu_tvm_submit_command_range(
            platform, model, 0u, initial_count);
        if (result != NPU_DRV_OK) {
            return result;
        }
        next_command = initial_count;
        for (command_index = 0u;
             command_index < model->command_count;
             command_index++) {
            result = npu_tvm_wait_and_ack(
                platform, model->command_ids[command_index]);
            if (result != NPU_DRV_OK) {
                return result;
            }
            if (next_command < model->command_count) {
                result = npu_tvm_submit_commands(
                    platform, model, next_command, 1u);
                if (result != NPU_DRV_OK) {
                    return result;
                }
                next_command++;
            }
        }
    }
    {
        uint64_t fence_result;
        return npu_drv_fence(
            platform->driver,
            platform->fence_max_cycles == 0u
                ? NPU_TVM_RUNTIME_DEFAULT_FENCE_CYCLES
                : platform->fence_max_cycles,
            &fence_result);
    }
}

int npu_tvm_runtime_register_platform(
    const npu_tvm_runtime_platform_t *platform)
{
    if (platform == (const npu_tvm_runtime_platform_t *)0 ||
        platform->driver == (npu_driver_t *)0 ||
        platform->arena_alloc == (npu_tvm_arena_alloc_fn)0 ||
        platform->arena_free == (npu_tvm_arena_free_fn)0 ||
        ((platform->lock == (npu_tvm_runtime_lock_fn)0) !=
         (platform->unlock == (npu_tvm_runtime_unlock_fn)0)) ||
        platform->driver->ops.mmio_read64 == (void *)0 ||
        platform->driver->ops.mmio_write64 == (void *)0 ||
        platform->driver->ops.submit_fixed_burst == (void *)0 ||
        platform->driver->ops.submit_response == (void *)0 ||
        platform->driver->ops.control_request == (void *)0) {
        return NPU_DRV_EINVAL;
    }
    npu_tvm_platform = *platform;
    npu_tvm_platform_registered = 1;
    return NPU_DRV_OK;
}

void npu_tvm_runtime_unregister_platform(void)
{
    memset(&npu_tvm_platform, 0, sizeof(npu_tvm_platform));
    npu_tvm_platform_registered = 0;
}

int32_t npu_tvm_runtime_invoke(
    const npu_tvm_runtime_model_t *model,
    DLTensor *const *inputs,
    int32_t num_inputs,
    DLTensor *const *outputs,
    int32_t num_outputs)
{
    npu_tvm_runtime_platform_t platform;
    npu_tvm_arena_layout_t layout;
    npu_tvm_dma_arena_t arena;
    npu_drv_global_address_config_t address_config;
    uint32_t index;
    int addresses_configured = 0;
    int core_started = 0;
    int arena_allocated = 0;
    int locked = 0;
    int result;

    if (npu_tvm_platform_registered == 0) {
        return NPU_DRV_ENOTSUP;
    }
    platform = npu_tvm_platform;
    result = npu_tvm_model_validate(model);
    if (result != NPU_DRV_OK) {
        return result;
    }
    if (inputs == (DLTensor *const *)0 ||
        outputs == (DLTensor *const *)0 ||
        num_inputs < 0 ||
        num_outputs < 0 ||
        (uint32_t)num_inputs != model->input_count ||
        (uint32_t)num_outputs != model->output_count) {
        return NPU_DRV_EINVAL;
    }
    for (index = 0u; index < model->input_count; index++) {
        uint8_t *data;
        result = npu_tvm_tensor_validate(
            inputs[index], &model->inputs[index], &data);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    for (index = 0u; index < model->output_count; index++) {
        uint8_t *data;
        result = npu_tvm_tensor_validate(
            outputs[index], &model->outputs[index], &data);
        if (result != NPU_DRV_OK) {
            return result;
        }
    }
    result = npu_tvm_arena_layout(model, &layout);
    if (result != NPU_DRV_OK) {
        return result;
    }

    if (platform.lock != (npu_tvm_runtime_lock_fn)0) {
        if (platform.lock(platform.context) != 0) {
            return NPU_DRV_EIO;
        }
        locked = 1;
    }

    result = npu_drv_soft_reset_wait(
        platform.driver,
        platform.task_poll_limit == 0u
            ? NPU_TVM_RUNTIME_DEFAULT_POLL_LIMIT
            : platform.task_poll_limit);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }

    memset(&arena, 0, sizeof(arena));
    if (platform.arena_alloc(
            platform.context,
            layout.total_bytes,
            NPU_TVM_RUNTIME_ARENA_ALIGNMENT,
            &arena) != 0) {
        if (arena.cpu_address != (void *)0 ||
            arena.allocation != (void *)0) {
            arena_allocated = 1;
        }
        result = NPU_DRV_ENOMEM;
        goto cleanup;
    }
    arena_allocated = 1;
    if (arena.cpu_address == (void *)0 ||
        arena.bytes < layout.total_bytes ||
        ((uintptr_t)arena.cpu_address &
         (NPU_TVM_RUNTIME_ARENA_ALIGNMENT - 1u)) != 0u ||
        (arena.physical_address &
         (NPU_TVM_RUNTIME_ARENA_ALIGNMENT - 1u)) != 0u ||
        arena.physical_address > NPU_DRV_PHYS_ADDR_MASK ||
        layout.total_bytes == 0u ||
        layout.total_bytes - 1u >
            NPU_DRV_PHYS_ADDR_MASK - arena.physical_address) {
        result = NPU_DRV_ERANGE;
        goto cleanup;
    }

    memset(arena.cpu_address, 0, layout.total_bytes);
    if (model->weight_bytes != 0u) {
        memcpy(
            (uint8_t *)arena.cpu_address +
                layout.region_offset[model->weight_base_select] +
                model->weight_region_offset,
            model->weights,
            model->weight_bytes);
    }
    for (index = 0u; index < model->input_count; index++) {
        const npu_tvm_runtime_binding_t *binding =
            &model->inputs[index];
        uint8_t *data;
        result = npu_tvm_tensor_validate(
            inputs[index], binding, &data);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        memcpy(
            (uint8_t *)arena.cpu_address +
                layout.region_offset[binding->base_select] +
                binding->region_offset,
            data,
            binding->bytes);
    }
    result = npu_tvm_prepare_direct_panels(model, &layout, &arena);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = npu_drv_sync_for_device(
        platform.driver, arena.cpu_address, layout.total_bytes);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }

    memset(&address_config, 0, sizeof(address_config));
    for (index = 1u;
         index < NPU_TVM_RUNTIME_REGION_COUNT;
         index++) {
        address_config.gaddr_bases[index] =
            arena.physical_address + layout.region_offset[index];
        address_config.region_bytes[index] =
            model->region_bytes[index];
    }
    address_config.m_axi_addr_base = arena.physical_address;
    address_config.m_axi_addr_limit =
        arena.physical_address + layout.total_bytes - 8u;
    addresses_configured = 1;
    result = npu_drv_configure_global_addresses(
        platform.driver, &address_config);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }

    result = npu_drv_start(platform.driver);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    core_started = 1;

    result = npu_tvm_execute(&platform, model);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    result = npu_tvm_restore_direct_panels(
        &platform, model, &layout, &arena);
    if (result != NPU_DRV_OK) {
        goto cleanup;
    }
    for (index = 0u; index < model->output_count; index++) {
        const npu_tvm_runtime_binding_t *binding =
            &model->outputs[index];
        uint8_t *source =
            (uint8_t *)arena.cpu_address +
            layout.region_offset[binding->base_select] +
            binding->region_offset;
        uint8_t *destination;
        result = npu_tvm_tensor_validate(
            outputs[index], binding, &destination);
        if (result != NPU_DRV_OK) {
            goto cleanup;
        }
        if (!npu_tvm_output_has_direct_restore(model, binding)) {
            result = npu_drv_sync_for_cpu(
                platform.driver, source, binding->bytes);
            if (result != NPU_DRV_OK) {
                goto cleanup;
            }
        }
        memcpy(destination, source, binding->bytes);
    }

cleanup:
    if (core_started != 0) {
        int cleanup_result = npu_drv_stop(platform.driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
        if (result != NPU_DRV_OK) {
            (void)npu_drv_soft_reset(platform.driver);
            (void)npu_drv_fault_clear(platform.driver);
        }
    }
    if (addresses_configured != 0) {
        if (result != NPU_DRV_OK && core_started == 0) {
            (void)npu_drv_soft_reset(platform.driver);
            (void)npu_drv_fault_clear(platform.driver);
        }
        int cleanup_result =
            npu_tvm_clear_device_addresses(platform.driver);
        if (result == NPU_DRV_OK && cleanup_result != NPU_DRV_OK) {
            result = cleanup_result;
        }
    }
    if (arena_allocated != 0) {
        platform.arena_free(platform.context, &arena);
    }
    if (locked != 0) {
        platform.unlock(platform.context);
    }
    return result;
}
