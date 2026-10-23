#include "qwen25_static_full_runtime.h"
#include <stdio.h>
#include <string.h>

enum { COUNT=8, PREFIX=6, KV_OFFSET=1024, BYTES=KV_OFFSET+8*12288 };
static unsigned char raw[BYTES];
typedef struct {unsigned launches,short_launches,reads,uart,contexts,kv_updates;} device_t;
static void u32(unsigned at,uint32_t v){for(unsigned i=0;i<4;i++)raw[at+i]=(uint8_t)(v>>(8*i));}
static void u64(unsigned at,uint64_t v){for(unsigned i=0;i<8;i++)raw[at+i]=(uint8_t)(v>>(8*i));}
static uint32_t configure(void *p,uint64_t addr,const qwen25_full_package_header_t *h)
{(void)p;return addr!=UINT64_C(0x1000000000)||h->kv_capacity_tokens!=8;}
static uint32_t write_l1(void *p,uint32_t addr,uint32_t v)
{(void)p;return addr!=0x100||v>=151936;}
static uint32_t context(void *p,uint32_t pos,uint32_t valid)
{device_t*d=p;if(valid!=pos+1||pos>=8)return 1;d->contexts++;return 0;}
static uint32_t launch(void *p,uint64_t addr,uint32_t count,uint64_t *cycles)
{
 device_t*d=p;
 if(addr!=UINT64_C(0x1000000200)||(count!=PREFIX&&count!=COUNT))return 1;
 d->launches++;d->kv_updates++;d->short_launches+=count==PREFIX;
 *cycles=count==PREFIX?20:100;return 0;
}
static uint32_t read_l1(void *p,uint32_t addr,uint32_t *v)
{device_t*d=p;if(addr!=0x200)return 1;d->reads++;*v=123;return 0;}
static uint32_t read_pe(void *p,qwen25_full_pe_counters_t *c)
{device_t*d=p;c->active_cycles=d->launches;c->issued_slots=d->launches*8;c->occupied_slots=d->launches*4;return 0;}
static void uart(void *p,uint32_t turn,uint32_t index,uint32_t token)
{device_t*d=p;(void)turn;(void)index;if(token==123)d->uart++;}
static void setup(void)
{
 memset(raw,0,sizeof(raw));
 u64(0,QWEN25_FULL_REUSABLE_PACKAGE_MAGIC);u32(8,2);u32(12,256);u32(16,256);u32(20,1);
 u32(28,8);u32(32,151936);u32(36,24);u32(40,2);u32(44,64);u32(48,2);u32(52,12288);
 u32(56,0x100);u32(60,0x200);u32(64,14);u32(68,COUNT);
 u64(72,BYTES);u64(80,256);u64(88,512);u64(96,640);u64(104,704);
 u64(112,768);u64(120,832);u64(128,KV_OFFSET);
 u64(256,QWEN25_FULL_REUSABLE_DESCRIPTOR_MAGIC);u32(264,2);u32(268,256);u32(272,7);
 u32(280,1);u32(292,8);u32(300,8);u32(304,1);u32(308,COUNT);u32(312,1);u32(316,1);
 u64(320,512);u64(328,COUNT*16);u64(384,1000);
 u64(392,QWEN25_FULL_PREFILL_ENTRY_MAGIC);u32(400,1);u32(404,PREFIX);
 const unsigned op[3]={44,46,4};
 for(unsigned i=0;i<3;i++)
   u64(512+(PREFIX-3+i)*16+8,((uint64_t)op[i]<<58)|UINT64_C(0xffffff110000)|(i==2?0xf000:0));
}
int main(void)
{
 device_t d={0};qwen25_full_session_t s;uint32_t token=0;
 qwen25_full_platform_t p={configure,write_l1,context,launch,read_l1,read_pe,uart,&d};
 setup();
 if(qwen25_full_session_init(&s,raw,UINT64_C(0x1000000000),&p)||s.prefill_command_count!=PREFIX)return 1;
 if(qwen25_full_begin_turn(&s)||qwen25_full_prefill_token(&s,11)||
    qwen25_full_prefill_token(&s,12)||d.reads||d.uart||d.short_launches!=2)return 2;
 if(qwen25_full_run_token(&s,13,1,&token)||token!=123||d.reads!=1||d.uart!=1||
    qwen25_full_end_turn(&s)||s.absolute_position!=3||s.retained_token_count!=3||s.turn_cycles!=140)return 3;
 if(qwen25_full_begin_turn(&s)||qwen25_full_run_token(&s,14,0,&token)||token!=123||
    d.reads!=2||d.uart!=1||d.launches!=4||d.kv_updates!=4||s.absolute_position!=4)return 4;
 /* Prefix is not inferred from a silent run; the latter still computes logits. */
 u32(404,COUNT);
 if(qwen25_full_session_init(&s,raw,UINT64_C(0x1000000000),&p)!=QWEN25_FULL_EPACKAGE)return 5;
 setup();raw[512+(PREFIX-2)*16]=1;
 if(qwen25_full_session_init(&s,raw,UINT64_C(0x1000000000),&p)!=QWEN25_FULL_EPACKAGE)return 6;
 setup();memset(raw+392,0,32);d=(device_t){0};
 if(qwen25_full_session_init(&s,raw,UINT64_C(0x1000000000),&p)||
    qwen25_full_begin_turn(&s)||qwen25_full_prefill_token(&s,15)||
    d.short_launches||d.reads!=1||d.launches!=1)return 7;
 puts("PREFILL_RUNTIME_PASS shared_graph shorter_prefix=2 kv_updates=4 silent_decode_preserved legacy_fallback malformed_footer_rejected");
 return 0;
}
