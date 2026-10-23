/* Replay real RTL task inputs with the production CModel kernels.  This
 * checks declared writes, including bytes whose value did not change.  It
 * does not establish whole-model correctness or detect every stray RTL
 * write outside those declared locations; layer/SoC acceptance is separate. */
#include "npu_cmodel.h"
#include "npu_wire.h"
#include "npu_inline.h"
#include "npu_bus_trace.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <inttypes.h>

enum {L1_BYTES=2*1024*1024};
static npu_bus_trace_entry_t trace_reads[8192],trace_writes[8192];
static uint32_t trace_read_hash[16384],trace_write_hash[16384];
static int read_file(const char *prefix,unsigned index,const char *suffix,void *data,size_t bytes)
{
    char path[1024];snprintf(path,sizeof(path),"%s.%04u.%s",prefix,index,suffix);
    FILE *f=fopen(path,"rb");if(!f)return -1;
    int ok=fread(data,1,bytes,f)==bytes;fclose(f);return ok?0:-1;
}
int main(int argc,char **argv)
{
    if(argc!=3) {
        fprintf(stderr,"usage: %s TRACE_PREFIX RECORD_COUNT\n",argv[0]);
        return 2;
    }
    char *end=NULL;
    unsigned long parsed=strtoul(argv[2],&end,10);
    if(!end || *end || parsed==0 || parsed>1024)return 2;
    unsigned count=(unsigned)parsed;
    npu_model_t *model=calloc(1,sizeof(*model));
    uint8_t *l1=calloc(1,L1_BYTES),*before=malloc(L1_BYTES),*after=malloc(L1_BYTES);
    uint8_t *written=calloc(1,L1_BYTES);
    uint8_t ddr[8]={0};npu_config_t config;npu_wire_limits_t limits;
    if(!model||!l1||!before||!after||!written)return 2;
    npu_config_reference(&config);config.l1_bytes=L1_BYTES;
    if(npu_model_init(model,&config,l1,L1_BYTES,ddr,sizeof(ddr))!=NPU_STATUS_SUCCESS)return 2;
    npu_wire_limits_reference(&limits);limits.l1_bytes=L1_BYTES;
    for(unsigned index=0;index<count;index++) {
        uint8_t descriptor[256];uint32_t info[5];uint64_t command_words[2];
        npu_task_request_t request;npu_cmd_t command;npu_wire_meta_t meta;
        memset(&command,0,sizeof(command));
        if(read_file(argv[1],index,"cmd",command_words,sizeof(command_words))||
           read_file(argv[1],index,"desc",descriptor,sizeof(descriptor))||
           read_file(argv[1],index,"info",info,sizeof(info))||
           read_file(argv[1],index,"before",before,L1_BYTES)||
           read_file(argv[1],index,"after",after,L1_BYTES))return 2;
        memcpy(l1,before,L1_BYTES);
        npu_status_t status=npu_wire_decode_cmd_with_meta(
            (const uint8_t *)command_words,16,&limits,&command,&meta);
        if(status!=NPU_STATUS_SUCCESS || command.engine!=NPU_ENGINE_COMPLEX ||
           command.opcode!=info[0] || command.command_id!=info[1])return 2;
        if(command.inline_format)
            status=npu_inline_decode_task(&command,&limits,&request,&meta);
        else
            status=npu_wire_decode_descriptor(&command,descriptor,256,&limits,&request,&meta);
        uint64_t progress=0;
        npu_bus_trace_t trace;
        if(!npu_bus_trace_begin(&trace,trace_reads,8192,trace_read_hash,16384,
            trace_writes,8192,trace_write_hash,16384,1,NULL,NULL))return 2;
        model->internal_bus_trace=&trace;
        if(status==NPU_STATUS_SUCCESS)
            status=npu_complex_execute(model,command.opcode,&request.desc.complex,&progress);
        model->internal_bus_trace=NULL;npu_bus_trace_end(&trace);
        if(trace.overflow)return 2;
        /* A concurrent DMA may update an operand after task admission.
         * A before/after snapshot is then not a valid arithmetic replay.
         * Ignore this kernel's own writes; detect changes to consumed input
         * bytes before attributing a mismatch to the Complex datapath. */
        memset(written,0,L1_BYTES);
        for(size_t entry=0;entry<trace.write_count;entry++) {
            const npu_bus_trace_entry_t *w=&trace.write[entry];
            if(w->space!=NPU_SPACE_L1 || w->addr>L1_BYTES-8)return 2;
            for(unsigned byte=0;byte<8;byte++)if(w->strb&(1u<<byte))
                written[w->addr+byte]=1;
        }
        unsigned changed=0,changed_first=L1_BYTES;
        for(size_t entry=0;entry<trace.read_count;entry++) {
            const npu_bus_trace_entry_t *r=&trace.read[entry];
            if(r->space!=NPU_SPACE_L1 || r->addr>L1_BYTES-8)return 2;
            for(unsigned byte=0;byte<8;byte++)if(r->strb&(1u<<byte)) {
                unsigned address=(unsigned)r->addr+byte;
                if(!written[address] && before[address]!=after[address]) {
                    changed++;
                    if(changed_first==L1_BYTES)changed_first=address;
                }
            }
        }
        if(changed) {
            printf("COMPLEX_TRACE_INPUT_CHANGED index=%u opcode=0x%x command=%u consumed_bytes=%u first=0x%x arithmetic_replay_valid=0\n",
                   index,info[0],info[1],changed,changed_first);
            return 2;
        }
        if(status!=info[2]||progress!=((uint64_t)info[3]|((uint64_t)info[4]<<32))) {
            printf("COMPLEX_TRACE_STATUS_FAIL index=%u opcode=0x%x cmodel=%u rtl=%u progress=%"PRIu64"\n",index,info[0],status,info[2],progress);
            return 1;
        }
        unsigned checked=0,mismatches=0,first=L1_BYTES,first_expected=0;
        for(size_t entry=0;entry<trace.write_count;entry++) {
            npu_bus_trace_entry_t *w=&trace.write[entry];
            if(w->space!=NPU_SPACE_L1 || w->addr>L1_BYTES-8)return 2;
            for(unsigned byte=0;byte<8;byte++)if(w->strb&(1u<<byte)) {
                unsigned address=(unsigned)w->addr+byte;
                uint8_t expected=(uint8_t)(w->data>>(byte*8));
                checked++;
                if(expected!=after[address]) {
                    mismatches++;
                    if(first==L1_BYTES){first=address;first_expected=expected;}
                }
            }
        }
        printf("COMPLEX_TRACE_COMPARE index=%u opcode=0x%x command=%u checked=%u mismatches=%u first=0x%x expected=0x%x actual=0x%x\n",
            index,info[0],info[1],checked,mismatches,first,
            first_expected,first==L1_BYTES?0:after[first]);
        fflush(stdout);
        if(mismatches) return 1;
    }
    puts("COMPLEX_TRACE_REPLAY_PASS");return 0;
}
