// Private ABI. Rust supplies bounded, nonoverlapping buffers for this call only.
#include <openvino/c/openvino.h>
#include <stdio.h>
#include <string.h>
#define CHECK(expr) do { ov_status_e st=(expr); if(st!=OK){snprintf(err,256,"%s: %s",#expr,ov_get_error_info(st));goto done;} } while(0)
#define REQUIRE(cond,msg) do {if(!(cond)){snprintf(err,256,"%s",msg);goto done;}}while(0)

int mn_ov_devices(char *dest, size_t cap, char *err) {
    ov_core_t *core=NULL;
    ov_available_devices_t list={0};
    size_t used=0;
    int ok=0;
    CHECK(ov_core_create(&core));
    CHECK(ov_core_get_available_devices(core,&list));
    for(size_t i=0;i<list.size;i++){
        int n=snprintf(dest+used,cap-used,"%s\n",list.devices[i]);
        REQUIRE(n>=0 && (size_t)n<cap-used,"device list too large");
        used+=(size_t)n;
    }
    ok=1;
done:
    ov_available_devices_free(&list);
    ov_core_free(core);
    return ok;
}

int mn_ov_run(const char *path,const char *device,const char *cache,
              const int64_t *dims,size_t rank,const float *input,size_t count,
              float *output,size_t capacity,size_t *written,int64_t *shape,size_t *out_rank,char *err) {
    ov_core_t *core=NULL; ov_model_t *model=NULL; ov_compiled_model_t *compiled=NULL;
    ov_output_const_port_t *in=NULL,*out=NULL;
    ov_partial_shape_t declared={0}, concrete={0};
    ov_shape_t expected={0},actual={0};
    ov_infer_request_t *req=NULL; ov_tensor_t *it=NULL,*ot=NULL;
    ov_element_type_e type; size_t n=1,bytes=0; void *buf=NULL;
    int ok=0;
    CHECK(ov_core_create(&core));
    CHECK(ov_core_read_model(core,path,NULL,&model));
    CHECK(ov_model_const_input(model,&in));
    CHECK(ov_port_get_element_type(in,&type));
    REQUIRE(type==F32,"input must be f32");
    CHECK(ov_port_get_partial_shape(in,&declared));
    REQUIRE(declared.rank.min==(int64_t)rank && declared.rank.max==(int64_t)rank && declared.dims,"rank mismatch or dynamic rank");
    for(size_t i=0;i<rank;i++){
        ov_dimension_t d=declared.dims[i];
        REQUIRE(dims[i]>0 && dims[i]>=d.min && (d.max<0 || dims[i]<=d.max),"input dimension outside model bounds");
    }
    CHECK(ov_partial_shape_create_static(rank,dims,&concrete));
    CHECK(ov_model_reshape_single_input(model,concrete));
    CHECK(ov_model_const_output(model,&out));
    CHECK(ov_port_get_element_type(out,&type));
    REQUIRE(type==F32,"output must be f32");
    CHECK(ov_const_port_get_shape(out,&expected));
    REQUIRE(expected.rank>=0 && expected.rank<=8,"output rank limit");
    for(int64_t i=0;i<expected.rank;i++){
        REQUIRE(expected.dims[i]>0 && (uint64_t)expected.dims[i]<=capacity/n,"output size exceeds budget");
        n*=(size_t)expected.dims[i];
    }
    if(*cache) CHECK(ov_core_compile_model(core,model,device,2,&compiled,"CACHE_DIR",cache));
    else CHECK(ov_core_compile_model(core,model,device,0,&compiled));
    CHECK(ov_compiled_model_create_infer_request(compiled,&req));
    CHECK(ov_infer_request_get_input_tensor(req,&it));
    CHECK(ov_tensor_get_byte_size(it,&bytes));
    REQUIRE(bytes==count*sizeof(float),"input byte count mismatch");
    CHECK(ov_tensor_data(it,&buf)); REQUIRE(buf,"missing input storage");
    memcpy(buf,input,bytes);
    CHECK(ov_infer_request_start_async(req));
    CHECK(ov_infer_request_wait(req));
    CHECK(ov_infer_request_get_output_tensor(req,&ot));
    CHECK(ov_tensor_get_shape(ot,&actual));
    REQUIRE(actual.rank==expected.rank,"output rank changed");
    for(int64_t i=0;i<actual.rank;i++) REQUIRE(actual.dims[i]==expected.dims[i],"output shape changed");
    CHECK(ov_tensor_get_byte_size(ot,&bytes));
    REQUIRE(bytes==n*sizeof(float),"output byte count mismatch");
    CHECK(ov_tensor_data(ot,&buf)); REQUIRE(buf,"missing output storage");
    memcpy(output,buf,bytes);
    for(int64_t i=0;i<actual.rank;i++) shape[i]=actual.dims[i];
    *out_rank=(size_t)actual.rank; *written=n; ok=1;
done:
    ov_tensor_free(ot); ov_tensor_free(it); ov_infer_request_free(req);
    ov_compiled_model_free(compiled); ov_output_const_port_free(out); ov_output_const_port_free(in);
    ov_shape_free(&actual); ov_shape_free(&expected);
    ov_partial_shape_free(&declared); ov_partial_shape_free(&concrete);
    ov_model_free(model); ov_core_free(core);
    return ok;
}
