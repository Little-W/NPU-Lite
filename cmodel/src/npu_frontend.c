#include "npu_cmodel.h"
#include "npu_wire.h"

#include <string.h>

static void npu_frontend_store_u32(uint8_t bytes[16],
                                   uint32_t offset,
                                   uint32_t value);
static void npu_frontend_store_u32(uint8_t bytes[16],
                                   uint32_t offset,
                                   uint32_t value)
{
    uint32_t index;
    for (index = 0u; index < 4u; index++) {
        bytes[offset + index] = (uint8_t)(value >> (index * 8u));
    }
}

static void npu_frontend_store_u64(uint8_t bytes[16],
                                   uint32_t offset,
                                   uint64_t value);
static int npu_frontend_l1_range(uint64_t address, uint64_t bytes);

enum {
    NPU_FRONTEND_CMD_MQR4_GEMM = 48u,
    NPU_FRONTEND_CMD_DYNAMIC_A8 = 50u,
    NPU_FRONTEND_CMD_MQR4_CONTINUE = 54u,
    NPU_FRONTEND_CMD_MQR4_INLINE = 55u,
    NPU_FRONTEND_CMD_DYNAMIC_A8_INLINE = 56u,
    NPU_FRONTEND_MQR4_PHASE_ACCUM = 1u,
    NPU_FRONTEND_MQR4_PHASE_REDUCE = 2u,
    NPU_FRONTEND_MQR4_PHASE_FINAL = 3u,
    NPU_FRONTEND_MQR4_DESC_BYTES = 256u,
    NPU_FRONTEND_L1_BYTES = 1u << 20u
};

static uint32_t npu_frontend_payload20(const npu_cmd_t *command,
                                       uint32_t lsb)
{
    uint64_t value;

    if (lsb < 64u) {
        value = command->inline_payload_lo >> lsb;
        if (lsb > 44u) {
            value |= (uint64_t)command->inline_payload_hi << (64u - lsb);
        }
    } else {
        value = (uint64_t)command->inline_payload_hi >> (lsb - 64u);
    }
    return (uint32_t)(value & UINT64_C(0xfffff));
}

static uint32_t npu_frontend_payload13(const npu_cmd_t *command,
                                       uint32_t lsb)
{
    uint64_t value;

    if (lsb < 64u) {
        value = command->inline_payload_lo >> lsb;
        if (lsb + 13u > 64u) {
            value |= (uint64_t)command->inline_payload_hi << (64u - lsb);
        }
    } else {
        value = (uint64_t)command->inline_payload_hi >> (lsb - 64u);
    }
    return (uint32_t)(value & UINT64_C(0x1fff));
}

static npu_status_t npu_frontend_dynamic_a8_inline(
    const npu_cmd_t *command,
    const npu_wire_limits_t *limits,
    npu_task_request_t *request,
    npu_wire_meta_t *meta)
{
    uint8_t descriptor[NPU_FRONTEND_MQR4_DESC_BYTES];
    uint32_t source_addr;
    uint32_t state_addr;
    uint32_t destination_addr;
    uint32_t length;
    uint32_t source_dtype;
    uint32_t source_stride;
    uint32_t destination_stride;
    npu_cmd_t descriptor_command;

    source_addr = npu_frontend_payload20(command, 0u);
    state_addr = npu_frontend_payload20(command, 20u);
    destination_addr = npu_frontend_payload20(command, 40u);
    length = npu_frontend_payload13(command, 60u);
    source_dtype = (uint32_t)((command->inline_payload_hi >> 9u) & 0x03u);
    if ((command->inline_payload_hi & UINT16_C(0xF800)) != 0u ||
        length == 0u || length > 4864u ||
        (source_dtype != NPU_DTYPE_INT8 &&
         source_dtype != NPU_DTYPE_INT32) ||
        source_addr == 0u || state_addr == 0u || destination_addr == 0u ||
        (state_addr & 63u) != 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    source_stride = source_dtype == NPU_DTYPE_INT8
        ? ((length + 7u) / 8u) * 8u
        : ((length + 1u) / 2u) * 8u;
    destination_stride = ((length + 7u) / 8u) * 8u;
    if (!npu_frontend_l1_range(source_addr,
                               source_dtype == NPU_DTYPE_INT8
                                   ? length : (uint64_t)length * 4u) ||
        !npu_frontend_l1_range(state_addr, 64u) ||
        !npu_frontend_l1_range(destination_addr, length)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    memset(descriptor, 0, sizeof(descriptor));
    descriptor[0x00u] = 1u;
    descriptor[0x01u] = 4u;
    descriptor[0x03u] = 1u;
    npu_frontend_store_u64(descriptor, 0x08u, source_addr);
    npu_frontend_store_u64(descriptor, 0x10u, state_addr);
    npu_frontend_store_u64(descriptor, 0x20u, destination_addr);
    npu_frontend_store_u32(descriptor, 0x38u,
                            UINT32_C(0x00011044) | source_dtype);
    npu_frontend_store_u32(descriptor, 0x3cu, command->command_id);
    npu_frontend_store_u32(descriptor, 0x40u, 1u);
    npu_frontend_store_u32(descriptor, 0x44u, length);
    npu_frontend_store_u32(descriptor, 0x48u, length);
    npu_frontend_store_u32(descriptor, 0x4cu, 24u);
    npu_frontend_store_u32(descriptor, 0x50u, source_stride);
    npu_frontend_store_u32(descriptor, 0x54u, 64u);
    npu_frontend_store_u32(descriptor, 0x5cu, destination_stride);
    descriptor_command = *command;
    descriptor_command.inline_format = 0u;
    descriptor_command.inline_dtype = NPU_DTYPE_INT32;
    return npu_wire_decode_descriptor(&descriptor_command, descriptor,
                                      sizeof(descriptor), limits,
                                      request, meta);
}

static int npu_frontend_l1_range(uint64_t address, uint64_t bytes)
{
    return address != 0u && bytes != 0u &&
           address < NPU_FRONTEND_L1_BYTES &&
           bytes <= NPU_FRONTEND_L1_BYTES - address;
}

static npu_status_t npu_frontend_mqr4_continue(
    const npu_model_t *model,
    const npu_cmd_t *command,
    npu_task_request_t *request)
{
    npu_matrix_mqr4_desc_t *descriptor;
    uint32_t base;
    uint32_t columns;
    uint32_t groups;
    uint32_t profile_group_bytes;

    if (model->mqr4_continue_cache_valid == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    memset(request, 0, sizeof(*request));
    request->cmd = *command;
    request->cmd.user_tag = command->command_id;
    request->desc_bytes = NPU_FRONTEND_MQR4_DESC_BYTES;
    request->desc_version =
        model->mqr4_continue_cache_desc.descriptor_version;
    descriptor = &request->desc.matrix_mqr4;
    *descriptor = model->mqr4_continue_cache_desc;

    if ((descriptor->descriptor_version != 2u &&
         descriptor->descriptor_version != 3u) ||
        (descriptor->phase != NPU_FRONTEND_MQR4_PHASE_ACCUM &&
         descriptor->phase != NPU_FRONTEND_MQR4_PHASE_FINAL) ||
        descriptor->last_tile != 0u || descriptor->tile_columns == 0u ||
        descriptor->tile_column_base > UINT32_MAX - descriptor->tile_columns) {
        return NPU_STATUS_BAD_DESC;
    }
    base = descriptor->tile_column_base + descriptor->tile_columns;
    if (base >= descriptor->n) {
        return NPU_STATUS_BAD_DESC;
    }
    columns = descriptor->n - base;
    if (columns > 16u) {
        columns = 16u;
    }
    groups = descriptor->k / 128u;
    profile_group_bytes = descriptor->descriptor_version == 3u
        ? ((columns + 1u) / 2u) * 8u : columns * 8u;

    descriptor->weights.addr = npu_frontend_payload20(command, 0u);
    descriptor->profile_addr = npu_frontend_payload20(command, 20u);
    descriptor->wide_accumulators.addr =
        npu_frontend_payload20(command, 40u);
    descriptor->output.addr = npu_frontend_payload20(command, 60u);
    descriptor->common_shifts.addr += descriptor->tile_columns;
    descriptor->tile_column_base = base;
    descriptor->tile_columns = columns;
    descriptor->first_tile = 0u;
    descriptor->last_tile = (uint8_t)(base + columns == descriptor->n);
    descriptor->profile_region_bytes = 64u +
        (uint64_t)groups * profile_group_bytes;
    descriptor->wide_accumulators.region_bytes =
        (uint64_t)columns *
        (descriptor->descriptor_version == 3u ? 8u : 16u);
    descriptor->common_shifts.region_bytes = columns;
    if (descriptor->phase == NPU_FRONTEND_MQR4_PHASE_FINAL) {
        descriptor->output.region_bytes = (uint64_t)columns * 2u;
    }

    if (groups == 0u || descriptor->k % 128u != 0u ||
        !npu_frontend_l1_range(descriptor->weights.addr,
                               descriptor->weights.region_bytes) ||
        !npu_frontend_l1_range(descriptor->profile_addr,
                               descriptor->profile_region_bytes) ||
        !npu_frontend_l1_range(descriptor->wide_accumulators.addr,
                               descriptor->wide_accumulators.region_bytes) ||
        !npu_frontend_l1_range(descriptor->common_shifts.addr,
                               descriptor->common_shifts.region_bytes) ||
        !npu_frontend_l1_range(descriptor->output.addr,
                               descriptor->output.region_bytes)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static npu_status_t npu_frontend_mqr4_inline(
    const npu_model_t *model,
    const npu_cmd_t *command,
    npu_task_request_t *request)
{
    npu_matrix_mqr4_desc_t *descriptor;
    const npu_matrix_mqr4_desc_t *template;
    uint32_t groups;
    uint32_t columns;
    uint32_t profile_group_bytes;
    uint32_t phase;

    if (model->mqr4_template_cache_valid == 0u) {
        return NPU_STATUS_BAD_DESC;
    }
    template = &model->mqr4_template_cache_desc;
    phase = command->timeout_class;
    if ((template->descriptor_version != 2u &&
         template->descriptor_version != 3u) ||
        template->phase != NPU_FRONTEND_MQR4_PHASE_ACCUM ||
        template->tile_column_base != 0u ||
        template->tile_columns == 0u || template->tile_columns > 16u ||
        template->first_tile == 0u || template->last_tile != 0u ||
        (phase != NPU_FRONTEND_MQR4_PHASE_ACCUM &&
         phase != NPU_FRONTEND_MQR4_PHASE_REDUCE &&
         phase != NPU_FRONTEND_MQR4_PHASE_FINAL)) {
        return NPU_STATUS_BAD_DESC;
    }
    memset(request, 0, sizeof(*request));
    request->cmd = *command;
    request->cmd.user_tag = command->command_id;
    request->desc_bytes = NPU_FRONTEND_MQR4_DESC_BYTES;
    request->desc_version = template->descriptor_version;
    descriptor = &request->desc.matrix_mqr4;
    *descriptor = *template;
    columns = template->tile_columns;
    descriptor->weights.addr = npu_frontend_payload20(command, 0u);
    descriptor->profile_addr = npu_frontend_payload20(command, 20u);
    descriptor->wide_accumulators.addr =
        npu_frontend_payload20(command, 40u);
    descriptor->output.addr = npu_frontend_payload20(command, 60u);
    descriptor->tile_column_base = 0u;
    descriptor->tile_columns = columns;
    descriptor->phase = phase;
    descriptor->first_tile = 1u;
    /* REDUCE consumes every ACCUM tile even though the compressed command
     * carries only tile-zero addresses.  Keep its phase boundary explicit;
     * RTL's inline decoder uses the same contract.  FINAL remains a normal
     * tiled stream and marks last only for the final N tile. */
    descriptor->last_tile = (uint8_t)(phase == NPU_FRONTEND_MQR4_PHASE_REDUCE ||
                                      columns == descriptor->n);
    groups = descriptor->k / 128u;
    profile_group_bytes = descriptor->descriptor_version == 3u
        ? ((columns + 1u) / 2u) * 8u : columns * 8u;
    descriptor->profile_region_bytes = 64u +
        (uint64_t)groups * profile_group_bytes;
    descriptor->wide_accumulators.region_bytes =
        (uint64_t)columns *
        (descriptor->descriptor_version == 3u ? 8u : 16u);
    descriptor->common_shifts.region_bytes = columns;
    descriptor->output.region_bytes = (uint64_t)columns * 2u;

    if (groups == 0u || descriptor->k % 128u != 0u ||
        !npu_frontend_l1_range(descriptor->weights.addr,
                               descriptor->weights.region_bytes) ||
        !npu_frontend_l1_range(descriptor->profile_addr,
                               descriptor->profile_region_bytes) ||
        !npu_frontend_l1_range(descriptor->wide_accumulators.addr,
                               descriptor->wide_accumulators.region_bytes) ||
        !npu_frontend_l1_range(descriptor->common_shifts.addr,
                               descriptor->common_shifts.region_bytes) ||
        !npu_frontend_l1_range(descriptor->output.addr,
                               descriptor->output.region_bytes)) {
        return NPU_STATUS_ADDR_FAULT;
    }
    return NPU_STATUS_SUCCESS;
}

static void npu_frontend_store_u64(uint8_t bytes[16],
                                   uint32_t offset,
                                   uint64_t value)
{
    uint32_t index;
    for (index = 0u; index < 8u; index++) {
        bytes[offset + index] =
            (uint8_t)(value >> (index * 8u));
    }
}

static uint32_t npu_frontend_free_tasks(const npu_model_t *model)
{
    uint32_t index;
    uint32_t free_count = 0u;

    for (index = 0u; index < model->config.task_entries; index++) {
        if (model->tasks[index].state == NPU_TASK_FREE) {
            free_count++;
        }
    }
    return free_count;
}

static int npu_frontend_descriptor_opcode_valid(
    npu_engine_t engine,
    uint8_t opcode)
{
    if (engine == NPU_ENGINE_CONTROL) {
        return opcode <= NPU_CTRL_SET_KV_WINDOW ||
               opcode == NPU_CTRL_EVENT_REARM_RANGE;
    }
    if (engine == NPU_ENGINE_DMA) {
        return (opcode >= NPU_DMA_COPY_1D &&
                opcode <= NPU_DMA_SPLIT) ||
               opcode == NPU_DMA_GATHER_ND ||
               opcode == NPU_DMA_SCATTER_ND;
    }
    if (engine == NPU_ENGINE_MATRIX) {
        return (opcode >= NPU_MATRIX_GEMM &&
                opcode <= NPU_MATRIX_GEMM_ACCUM_HOLD) ||
               opcode == NPU_MATRIX_MQR4_GEMM;
    }
    if (engine == NPU_ENGINE_VECTOR) {
        return opcode >= NPU_VECTOR_ADD &&
               opcode <= NPU_VECTOR_RELU;
    }
    if (engine == NPU_ENGINE_COMPLEX) {
        return opcode == NPU_COMPLEX_ACT ||
               opcode == NPU_COMPLEX_SOFTMAX ||
               opcode == NPU_COMPLEX_NORM ||
               opcode == NPU_COMPLEX_ROPE ||
               opcode == NPU_COMPLEX_STAT ||
               opcode == NPU_COMPLEX_I2F ||
               opcode == NPU_COMPLEX_ADD_RESCALE ||
               opcode == NPU_COMPLEX_MUL_RESCALE ||
               opcode == NPU_COMPLEX_REQUANTIZE ||
               opcode == NPU_COMPLEX_FP32_ADD ||
               opcode == NPU_COMPLEX_FP32_SUM ||
               opcode == NPU_COMPLEX_FP32_MAC ||
               opcode == NPU_COMPLEX_FP32_MUL_SCALE ||
               opcode == NPU_COMPLEX_FP32_REQUANTIZE ||
               opcode == NPU_COMPLEX_ARGMAX ||
               opcode == NPU_COMPLEX_FP32_REDUCE_MAC ||
               opcode == NPU_COMPLEX_MIXED_FMA ||
               opcode == NPU_COMPLEX_ONLINE_SOFTMAX_PV ||
               opcode == NPU_COMPLEX_DYNAMIC_A8;
    }
    return 0;
}

static uint64_t npu_frontend_response(uint16_t command_id,
                                      npu_status_t status,
                                      uint32_t free_count)
{
    if (free_count > 255u) {
        free_count = 255u;
    }
    return (uint64_t)(command_id & 0x0fffu) |
           ((uint64_t)((uint8_t)status) << 12) |
           ((uint64_t)free_count << 20);
}

static uint16_t npu_frontend_command_id(uint64_t low_beat,
                                        uint64_t high_beat,
                                        uint8_t descriptor_diagnostic_mode)
{
    if (descriptor_diagnostic_mode != 0u) {
        return (uint16_t)((low_beat >> 48u) & 0x0fffu);
    }
    (void)low_beat;
    return (uint16_t)((high_beat >> 48u) & 0x03ffu);
}

npu_status_t npu_model_submit_wire(npu_model_t *model,
                                   uint64_t low_beat,
                                   uint64_t high_beat)
{
    uint8_t cmd_wire[NPU_WIRE_CMD_BYTES];
    npu_wire_limits_t limits;
    npu_wire_meta_t meta;
    npu_task_request_t request;
    npu_cmd_t command;
    const uint8_t *descriptor;
    size_t descriptor_bytes;
    npu_status_t status;
    uint8_t opcode_field;

    if (model == (npu_model_t *)0) {
        return NPU_STATUS_BAD_DESC;
    }
    npu_frontend_store_u64(cmd_wire, 0u, low_beat);
    npu_frontend_store_u64(cmd_wire, 8u, high_beat);
    opcode_field = (uint8_t)((high_beat >> 58u) & UINT64_C(0x3f));
    if (opcode_field == NPU_FRONTEND_CMD_MQR4_GEMM ||
        opcode_field == NPU_FRONTEND_CMD_DYNAMIC_A8) {
        model->mqr4_continue_cache_valid = 0u;
        model->mqr4_template_cache_valid = 0u;
    }
    npu_wire_limits_reference(&limits);
    limits.l1_bytes = model->config.l1_bytes;
    /* The transaction-level frontend has no LSC register file.  Its inline
     * parameter window is rooted at L1 byte zero; the cycle model below
     * supplies the programmed PARAM_L1_BASE value. */
    limits.param_l1_base = 0u;
    limits.gaddr_limit = model->gaddr_addr_limit + UINT64_C(8);
    for (uint32_t base = 0u; base < 6u; base++) {
        limits.gaddr_base[base] = model->gaddr_base[base];
    }
    limits.dma_max_burst_beats =
        model->config.dma_max_burst_beats;
    limits.dma_max_outstanding =
        model->config.dma_outstanding;
    limits.mt = model->config.mt;
    limits.kt = model->config.kt;
    limits.nt = model->config.nt;
    limits.cme_scratch_elems =
        model->config.cme_scratch_elems;

    if (model->descriptor_diagnostic_mode != 0u) {
        status = npu_cmd_decode_descriptor(
            low_beat, high_beat, &command);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (!npu_frontend_descriptor_opcode_valid(
                command.engine, command.opcode)) {
            return NPU_STATUS_ILLEGAL_OPCODE;
        }
        status = npu_wire_validate_cmd_address(
            &command, &limits, &meta);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        descriptor_bytes =
            npu_wire_descriptor_bytes(command.engine);
        if (descriptor_bytes == 0u ||
            command.desc_addr > model->ddr_size ||
            descriptor_bytes >
                model->ddr_size - (size_t)command.desc_addr) {
            return NPU_STATUS_ADDR_FAULT;
        }
        descriptor = &model->ddr[(size_t)command.desc_addr];
        status = npu_wire_decode_descriptor(
            &command, descriptor, descriptor_bytes,
            &limits, &request, &meta);
    } else {
        status = npu_wire_decode_cmd_with_meta(
            cmd_wire, sizeof(cmd_wire), &limits, &command, &meta);
        if (status != NPU_STATUS_SUCCESS) {
            return status;
        }
        if (opcode_field == NPU_FRONTEND_CMD_MQR4_CONTINUE) {
            status = npu_frontend_mqr4_continue(
                model, &command, &request);
            if (status != NPU_STATUS_SUCCESS) {
                model->mqr4_continue_cache_valid = 0u;
                return status;
            }
        } else if (opcode_field == NPU_FRONTEND_CMD_MQR4_INLINE) {
            status = npu_frontend_mqr4_inline(
                model, &command, &request);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        } else if (opcode_field == NPU_FRONTEND_CMD_DYNAMIC_A8_INLINE) {
            status = npu_frontend_dynamic_a8_inline(
                &command, &limits, &request, &meta);
            if (status != NPU_STATUS_SUCCESS) {
                return status;
            }
        } else if (command.inline_format == 0u &&
            ((command.engine == NPU_ENGINE_MATRIX &&
              command.opcode == NPU_MATRIX_MQR4_GEMM) ||
             (command.engine == NPU_ENGINE_COMPLEX &&
              command.opcode == NPU_COMPLEX_DYNAMIC_A8))) {
            descriptor_bytes = npu_wire_descriptor_bytes(command.engine);
            if (command.desc_addr > model->ddr_size ||
                descriptor_bytes == 0u ||
                descriptor_bytes >
                    model->ddr_size - (size_t)command.desc_addr) {
                return NPU_STATUS_ADDR_FAULT;
            }
            descriptor = &model->ddr[(size_t)command.desc_addr];
            status = npu_wire_decode_descriptor(
                &command, descriptor, descriptor_bytes,
                &limits, &request, &meta);
        } else {
            status = npu_wire_decode_task(
                cmd_wire, sizeof(cmd_wire),
                (const uint8_t *)0, 0u,
                &limits, &request, &meta);
        }
    }
    if (status != NPU_STATUS_SUCCESS) {
        return status;
    }
    status = npu_model_submit(model, &request);
    if (status == NPU_STATUS_SUCCESS &&
        command.engine == NPU_ENGINE_MATRIX &&
        command.opcode == NPU_MATRIX_MQR4_GEMM &&
        (request.desc.matrix_mqr4.descriptor_version == 2u ||
         request.desc.matrix_mqr4.descriptor_version == 3u)) {
        model->mqr4_continue_cache_desc = request.desc.matrix_mqr4;
        model->mqr4_continue_cache_valid = 1u;
        if (opcode_field == NPU_FRONTEND_CMD_MQR4_GEMM &&
            request.desc.matrix_mqr4.descriptor_version >= 2u &&
            request.desc.matrix_mqr4.descriptor_version <= 3u &&
            request.desc.matrix_mqr4.phase == NPU_FRONTEND_MQR4_PHASE_ACCUM &&
            request.desc.matrix_mqr4.tile_column_base == 0u &&
            request.desc.matrix_mqr4.first_tile != 0u &&
            request.desc.matrix_mqr4.last_tile == 0u) {
            model->mqr4_template_cache_desc = request.desc.matrix_mqr4;
            model->mqr4_template_cache_valid = 1u;
        }
    } else if (opcode_field == NPU_FRONTEND_CMD_MQR4_CONTINUE) {
        model->mqr4_continue_cache_valid = 0u;
    }
    return status;
}

void npu_model_cycle_io(npu_model_t *model,
                        const npu_host_inputs_t *inputs,
                        npu_host_outputs_t *outputs)
{
    uint16_t command_id;
    npu_status_t status;
    int command_handshake;
    int response_handshake;

    if (model == (npu_model_t *)0 ||
        inputs == (const npu_host_inputs_t *)0 ||
        outputs == (npu_host_outputs_t *)0) {
        return;
    }
    outputs->cmd_ready = 0u;
    outputs->cmd_rsp_valid = model->cfe.response_valid;
    outputs->cmd_rsp_data = model->cfe.response_data;
    outputs->cycle = model->cycle;

    if (inputs->core_reset_n == 0u ||
        inputs->noc_reset_n == 0u) {
        npu_model_reset(model);
        outputs->cmd_rsp_valid = 0u;
        outputs->cmd_rsp_data = 0u;
        outputs->cycle = 0u;
        return;
    }

    if (model->cfe.response_valid == 0u) {
        if (model->cfe.have_low_beat != 0u ||
            npu_frontend_free_tasks(model) != 0u) {
            outputs->cmd_ready = 1u;
        }
    }
    command_handshake =
        inputs->cmd_valid != 0u && outputs->cmd_ready != 0u;
    response_handshake =
        model->cfe.response_valid != 0u &&
        inputs->cmd_rsp_ready != 0u;

    if (response_handshake) {
        model->cfe.response_valid = 0u;
    }

    if (command_handshake) {
        if (model->cfe.have_low_beat == 0u) {
            if (inputs->cmd_first == 0u ||
                inputs->cmd_last != 0u) {
                command_id =
                    (uint16_t)((inputs->cmd_data >> 48) & 0x0fffu);
                model->cfe.response_data =
                    npu_frontend_response(
                        command_id, NPU_STATUS_BAD_DESC,
                        npu_frontend_free_tasks(model));
                model->cfe.response_valid = 1u;
            } else {
                model->cfe.low_beat = inputs->cmd_data;
                model->cfe.have_low_beat = 1u;
                model->cfe.wait_cycles = 0u;
            }
        } else {
            command_id = npu_frontend_command_id(
                model->cfe.low_beat, inputs->cmd_data,
                model->descriptor_diagnostic_mode);
            if (inputs->cmd_first != 0u ||
                inputs->cmd_last == 0u) {
                status = NPU_STATUS_BAD_DESC;
            } else {
                status = npu_model_submit_wire(
                    model, model->cfe.low_beat, inputs->cmd_data);
            }
            model->cfe.response_data =
                npu_frontend_response(
                    command_id, status,
                    npu_frontend_free_tasks(model));
            model->cfe.response_valid = 1u;
            model->cfe.have_low_beat = 0u;
            model->cfe.wait_cycles = 0u;
        }
    } else if (model->cfe.have_low_beat != 0u &&
               model->config.cfe_beat_timeout != 0u) {
        model->cfe.wait_cycles++;
        if (model->cfe.wait_cycles >=
            model->config.cfe_beat_timeout) {
            command_id =
                model->descriptor_diagnostic_mode != 0u
                    ? (uint16_t)(
                          (model->cfe.low_beat >> 48u) &
                          0x0fffu)
                    : 0u;
            model->cfe.response_data =
                npu_frontend_response(
                    command_id, NPU_STATUS_TIMEOUT,
                    npu_frontend_free_tasks(model));
            model->cfe.response_valid = 1u;
            model->cfe.have_low_beat = 0u;
            model->cfe.wait_cycles = 0u;
        }
    }
    npu_model_step(model, 1u);
}
