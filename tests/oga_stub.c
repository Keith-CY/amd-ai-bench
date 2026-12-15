/* Minimal test double for token accounting, no inference. */
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct {size_t n, end;size_t batch;int32_t token[4]; } Item;
static int items=0,stops=0;
void *make(Item **i){*i=calloc(1,sizeof(Item));items++;return NULL;}
void drop(Item *i){if(i)items--;free(i);}
void OgaShutdown(){if(items)abort();stops++;}
void OgaSetTelemetryEnabled(bool e){}
char *OgaResultGetError(void *p){return "simulated error";}
void OgaDestroyResult(void *p){}
void *OgaCreateModel(char *p, Item **o){return make(o);}
void OgaDestroyModel(Item *p){drop(p);}
void *OgaCreateGeneratorParams(Item *p,Item **o){return make(o);}
void OgaDestroyGeneratorParams(Item *p){drop(p);}
void *OgaGeneratorParamsSetSearchNumber(Item *p,char *n,double v){
 if(!strcmp(n,"max_length"))p->end=(size_t)v;
 if(!strcmp(n,"batch_size"))p->batch=(size_t)v;
 return NULL;
}
void *OgaCreateGenerator(Item *m,Item *p,Item **o){make(o);(*o)->end=p->end;(*o)->batch=p->batch;return NULL;}
void OgaDestroyGenerator(Item *p){drop(p);}
void *OgaGenerator_AppendTokens(Item *p,int32_t *tokens,size_t n){
 if(tokens[0]<0||tokens[0]>=100)return (void*)1;
 p->n=n/p->batch;
 return NULL;
}
bool OgaGenerator_IsDone(Item *p){return p->n>=p->end;}
void *OgaGenerator_GenerateNextToken(Item *p){p->n++;p->token[0]++;return NULL;}
void *OgaGenerator_GetNextTokens(Item *p,int32_t **t,size_t *n){*n=p->batch;*t=p->token;return NULL;}
size_t OgaGenerator_GetSequenceCount(Item *p,size_t i){return p->n;}

void *OgaModelGetDeviceType(Item *m, char **result){*result=strdup("AMDGPU");return NULL;}
void OgaDestroyString(char *s){free(s);}
